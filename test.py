import base64
import fitz  # PyMuPDF
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
)

MODEL = "glm-ocr"   # имя модели в LM Studio


def pdf_to_images(pdf_path):
    doc = fitz.open(pdf_path)

    pages = []

    for page in doc:
        pix = page.get_pixmap(dpi=300)
        img_bytes = pix.tobytes("png")
        pages.append(img_bytes)

    return pages


def ocr_page(image_bytes):
    image_b64 = base64.b64encode(image_bytes).decode()

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract ALL text exactly as written.\n"
                            "Preserve line breaks.\n"
                            "Return only the text."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        },
                    },
                ],
            }
        ],
    )

    return response.choices[0].message.content


pdf = "D:/Обращения/Appeals/{1718d705-bcb4-4ca0-8eed-df34696c99e5}/136-5.pdf"

pages = pdf_to_images(pdf)

result = []

for i, page in enumerate(pages, 1):
    print(f"OCR page {i}/{len(pages)}...")
    result.append(ocr_page(page))

text = "\n\n====================\n\n".join(result)

with open("output.md", "w", encoding="utf-8") as f:
    f.write(text)

print("Done!")
