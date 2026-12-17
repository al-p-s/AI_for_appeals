"""Lazy loader and New256 inference engine for fine-tuned T-Decision-1-4B."""

from collections import defaultdict
import json
import logging
from pathlib import Path
import threading
from typing import Dict, List, Optional, Set, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

from src.appeal_processor.config import (
    CATS_L2_PATH,
    CATS_L3_PATH,
    CATS_L4_PATH,
    FIELDS_CONFIG_PATH,
    TDECISION_FIELDS_ADAPTER_DIR,
    TDECISION_HIERARCHY_ADAPTER_DIR,
    TDECISION_LOAD_IN_4BIT,
    TDECISION_MODEL_DIR,
)

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 12000
MAX_INPUT_TOKENS = 4096

LABELS: Tuple[str, ...] = tuple(
    """
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN
AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BR BS BT
BU BV BW BX BY CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC
DD DE DF DG DH DI DJ DK DL DM DN DO DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK
EL EM EN EO EP EQ ER ES ET EU EV EW EX EZ FA FB FC FD FE FF FG FH FI FK FL FM FN FO FP FR FS
FT FU FW FX FY GA GB GC GD GE GF GG GH GI GL GM GN GO GP GR GS GT GU GV GW GX GY HA HB HC HD
HE HF HG HH HI HK HL HM HN HO HP HQ HR HS HT HU HV HW HX HY HZ IA IB IC ID IE IF IG IH II IJ
IK IL IM IN IO IP IQ IR IS IT IU IV IW IX IZ JA JB JC JD JE JI JJ JK JM JO JP JR JS JT JU
""".split()
)


def to_l2(code: str) -> str:
    return ".".join(code.split(".")[:2]) + ".0000.0000"


def to_l3(code: str) -> str:
    return ".".join(code.split(".")[:3]) + ".0000"


class TDecisionEngine:
    """Thread-safe wrapper around T-Decision-1-4B (Multi-Adapter QLoRA) with New256 scoring."""

    def __init__(
        self,
        model_dir: Path = TDECISION_MODEL_DIR,
        hierarchy_adapter_dir: Optional[Path] = TDECISION_HIERARCHY_ADAPTER_DIR,
        fields_adapter_dir: Optional[Path] = TDECISION_FIELDS_ADAPTER_DIR,
        load_in_4bit: bool = TDECISION_LOAD_IN_4BIT,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.hierarchy_adapter_dir = Path(hierarchy_adapter_dir) if hierarchy_adapter_dir else None
        self.fields_adapter_dir = Path(fields_adapter_dir) if fields_adapter_dir else None
        self.load_in_4bit = load_in_4bit
        self._verified_labels = False
        self._lock = threading.Lock()
        self._loaded_adapters: Set[str] = set()
        self._adapter_aliases: Dict[str, str] = {}
        self._active_adapter: Optional[str] = None

        profile_path = self.model_dir / "new256-profile.json"
        if not profile_path.is_file():
            raise FileNotFoundError(f"Missing new256-profile.json in {self.model_dir}")
        self.token_ids: List[int] = json.loads(profile_path.read_text(encoding="utf-8"))["token_ids"]

        hier_exists = bool(self.hierarchy_adapter_dir and self.hierarchy_adapter_dir.is_dir())
        fields_exists = bool(self.fields_adapter_dir and self.fields_adapter_dir.is_dir())
        adapters_to_load: List[Tuple[str, Path]] = []
        if hier_exists and fields_exists:
            if self.hierarchy_adapter_dir.resolve() == self.fields_adapter_dir.resolve():
                adapters_to_load.append(("hierarchy", self.hierarchy_adapter_dir))
                self._adapter_aliases["fields"] = "hierarchy"
            else:
                adapters_to_load.append(("hierarchy", self.hierarchy_adapter_dir))
                adapters_to_load.append(("fields", self.fields_adapter_dir))
        elif hier_exists:
            adapters_to_load.append(("hierarchy", self.hierarchy_adapter_dir))
            self._adapter_aliases["fields"] = "hierarchy"
        elif fields_exists:
            adapters_to_load.append(("fields", self.fields_adapter_dir))
            self._adapter_aliases["hierarchy"] = "fields"

        logger.info(
            "Loading T-Decision-1 from %s (adapters=%s, load_in_4bit=%s)...",
            self.model_dir,
            {name: str(p) for name, p in adapters_to_load} or "none",
            self.load_in_4bit,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))

        if self.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base = AutoModelForImageTextToText.from_pretrained(
                str(self.model_dir),
                quantization_config=bnb_config,
                device_map="cuda" if torch.cuda.is_available() else "auto",
                use_kernels=False,
            )
            if adapters_to_load:
                first_name, first_path = adapters_to_load[0]
                peft_model = PeftModel.from_pretrained(base, str(first_path), adapter_name=first_name)
                self._loaded_adapters.add(first_name)
                for extra_name, extra_path in adapters_to_load[1:]:
                    peft_model.load_adapter(str(extra_path), adapter_name=extra_name)
                    self._loaded_adapters.add(extra_name)
                peft_model.set_adapter(first_name)
                self._active_adapter = first_name
                self.model = peft_model.eval()
                self.load_mode = "4bit_multi_peft" if len(self._loaded_adapters) > 1 else "4bit_peft"
            else:
                self.model = base.eval()
                self.load_mode = "4bit_base"
        else:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            device_map = "cuda" if torch.cuda.is_available() else "cpu"
            base = AutoModelForImageTextToText.from_pretrained(
                str(self.model_dir),
                dtype=dtype,
                device_map=device_map,
                use_kernels=False,
            )
            if len(adapters_to_load) == 1:
                first_name, first_path = adapters_to_load[0]
                peft_model = PeftModel.from_pretrained(base, str(first_path), adapter_name=first_name)
                self.model = peft_model.merge_and_unload().eval()
                self.load_mode = "bf16_merged"
            elif len(adapters_to_load) > 1:
                first_name, first_path = adapters_to_load[0]
                peft_model = PeftModel.from_pretrained(base, str(first_path), adapter_name=first_name)
                self._loaded_adapters.add(first_name)
                for extra_name, extra_path in adapters_to_load[1:]:
                    peft_model.load_adapter(str(extra_path), adapter_name=extra_name)
                    self._loaded_adapters.add(extra_name)
                peft_model.set_adapter(first_name)
                self._active_adapter = first_name
                self.model = peft_model.eval()
                self.load_mode = "bf16_multi_peft"
            else:
                self.model = base.eval()
                self.load_mode = "bf16_base"

        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            logger.info(
                "T-Decision-1 loaded (%s, active_adapter=%s, loaded=%s). CUDA memory allocated: %.2f GB",
                self.load_mode,
                self._active_adapter,
                sorted(self._loaded_adapters),
                vram_gb,
            )
        else:
            logger.info("T-Decision-1 loaded (%s) on CPU.", self.load_mode)

        # Load category hierarchy and field definitions
        self.cats_l2: List[dict] = json.loads(CATS_L2_PATH.read_text(encoding="utf-8"))["categories"]
        self.cats_l3: List[dict] = json.loads(CATS_L3_PATH.read_text(encoding="utf-8"))["categories"]
        self.cats_l4: List[dict] = json.loads(CATS_L4_PATH.read_text(encoding="utf-8"))["categories"]

        self.l3_by_l2: Dict[str, List[dict]] = defaultdict(list)
        for cat in self.cats_l3:
            self.l3_by_l2[to_l2(cat["code"])].append(cat)

        self.l4_by_l3: Dict[str, List[dict]] = defaultdict(list)
        for cat in self.cats_l4:
            self.l4_by_l3[to_l3(cat["code"])].append(cat)

        self.name_by_l2: Dict[str, str] = {cat["code"]: cat["name"] for cat in self.cats_l2}
        self.fields_config: List[dict] = json.loads(FIELDS_CONFIG_PATH.read_text(encoding="utf-8"))

    def set_adapter(self, adapter_name: Optional[str]) -> None:
        """Switch active LoRA adapter if multiple adapters are loaded."""
        if not adapter_name or not self._loaded_adapters:
            return
        target = self._adapter_aliases.get(adapter_name, adapter_name)
        if target not in self._loaded_adapters or target == self._active_adapter:
            return
        self.model.set_adapter(target)
        self._active_adapter = target

    def score_options(
        self,
        state_text: str,
        instructions: str,
        options: List[str],
        adapter_name: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Score candidate options via New256 single-step logit extraction."""
        if not options:
            return []
        if len(options) == 1:
            return [(options[0], 1.0)]
        if len(options) > len(LABELS):
            raise ValueError(f"Too many options ({len(options)} > {len(LABELS)})")

        codes = LABELS[: len(options)]
        options_block = "\n".join(f"{code}: {opt}" for code, opt in zip(codes, options))

        def _build_prompt(state_s: str) -> str:
            state_json = json.dumps(state_s, ensure_ascii=False, separators=(",", ":"))
            content = (
                "Decide using the state below. Return only the label of the best option.\n"
                f"State:\n{state_json}\n"
                f"Question:\n{instructions}\n"
                f"Options:\n{options_block}"
            )
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        state_str = (state_text or "").strip()
        if len(state_str) > MAX_TEXT_CHARS:
            state_str = state_str[:9000] + "\n...\n" + state_str[-3000:]

        empty_ids = self.tokenizer.encode(_build_prompt(""), add_special_tokens=False)
        state_budget = max(256, MAX_INPUT_TOKENS - len(empty_ids) - 16)
        state_ids = self.tokenizer.encode(state_str, add_special_tokens=False)
        if len(state_ids) > state_budget:
            head_n = int(state_budget * 0.75)
            tail_n = state_budget - head_n - 4
            if tail_n > 20:
                state_str = (
                    self.tokenizer.decode(state_ids[:head_n], skip_special_tokens=True)
                    + "\n...\n"
                    + self.tokenizer.decode(state_ids[-tail_n:], skip_special_tokens=True)
                )
            else:
                state_str = self.tokenizer.decode(state_ids[:state_budget], skip_special_tokens=True)

        prompt = _build_prompt(state_str)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_INPUT_TOKENS:
            shrunk = max(128, state_budget - (len(prompt_ids) - MAX_INPUT_TOKENS + 16))
            head_n = int(shrunk * 0.75)
            tail_n = shrunk - head_n - 4
            state_str = (
                self.tokenizer.decode(state_ids[:head_n], skip_special_tokens=True)
                + "\n...\n"
                + self.tokenizer.decode(state_ids[-tail_n:], skip_special_tokens=True)
                if tail_n > 20
                else self.tokenizer.decode(state_ids[:shrunk], skip_special_tokens=True)
            )
            prompt = _build_prompt(state_str)

        if not self._verified_labels:
            base_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            exts = self.tokenizer([prompt + c for c in codes], add_special_tokens=False)["input_ids"]
            if any(not ids or ids[:-1] != base_ids for ids in exts):
                raise RuntimeError("New256 label is not 1 token after assistant prefix")
            if [ids[-1] for ids in exts] != self.token_ids[: len(codes)]:
                raise RuntimeError("Label token IDs mismatch new256-profile.json")
            self._verified_labels = True

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(self.model.device)

        with self._lock:
            self.set_adapter(adapter_name)
            with torch.inference_mode():
                logits = self.model(**enc, use_cache=False, logits_to_keep=1).logits[0, -1, :]
                option_logits = logits[self.token_ids[: len(options)]].float()
                probs = torch.softmax(option_logits, dim=-1).cpu().tolist()

        return list(zip(options, probs))


_engine: Optional[TDecisionEngine] = None


def get_tdecision() -> TDecisionEngine:
    """Return the lazily initialized TDecisionEngine singleton."""
    global _engine
    if _engine is None:
        _engine = TDecisionEngine()
    return _engine


def load_tdecision_model() -> TDecisionEngine:
    """Explicitly warm-load T-Decision-1 at service startup."""
    return get_tdecision()
