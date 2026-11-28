<div dir="rtl">

# rag-chat: دستیار RAG فارسی (FastAPI + Chroma + Gemini)

سرویس پرسش‌وپاسخ روی یک PDF فارسی («گزارش فنی دستیار هوشمند کدنالوژی»، ۶ صفحه). فقط از متن سند جواب می‌دهد، صفحه‌ی منبع را ذکر می‌کند و اگر جواب در سند نباشد، رد می‌کند.

## معماری

```mermaid
flowchart LR
U[Client / Streamlit UI] --> API[FastAPI /ask]
API --> S{Smalltalk?}
S -- yes --> R[Fixed reply, no LLM]
S -- no --> E[Embed query: multilingual-e5-small]
E --> V[(Chroma: top-4 chunks)]
V --> T{distance <= 0.36?}
T -- no --> N[Not found reply, no LLM]
T -- yes --> G[Gemini + grounded prompt]
G --> A[Answer + page sources]
A --> L[(PostgreSQL / SQLite log)]
```

- Ingestion (ingest.py): استخراج متن با PyMuPDF، نرمال‌سازی فارسی (textclean.py: NFKC و اصلاح لیگاتور)، تبدیل ردیف جدول‌ها به جمله با page.find_tables()، chunk های ۵۰۰ کاراکتری با overlap ۱۰۰، embedding با intfloat/multilingual-e5-small و ذخیره در Chroma.
- Retrieval (rag.py): ۴ chunk نزدیک‌تر، با آستانه‌ی فاصله MAX_DISTANCE = 0.36.
- Generation (llm.py): Gemini با SDK google-genai. پرامپت سیستم فقط اجازه‌ی جواب از بخش‌های شماره‌دار را می‌دهد و در غیر این صورت جمله‌ی ثابت «پیدا نکردم» را می‌خواهد.
- API (app/main.py): GET /health و POST /ask که answer، sources، best_distance و llm_called را برمی‌گرداند.
- Logging (logger.py): اگر DATABASE_URL تنظیم باشد PostgreSQL، وگرنه SQLite (data/logs.db). خطای لاگ هیچ‌وقت API را خراب نمی‌کند.

## ارزیابی

مجموعه‌ی طلایی: ۲۳ سؤال (۱۵ پاسخ‌دار و ۸ بی‌پاسخ) در eval_set.json و ۳ سؤال held-out در eval_heldout.json. اجرا: python evaluate.py.

| مرحله                                                          | Retrieval hit | Answer ok | Refusal ok |
| -------------------------------------------------------------- | ------------- | --------- | ---------- |
| اجرای اول، threshold 0.40                                      | 15/15         | 11/15     | 7/8        |
| بعد از اصلاح ارزیاب (ارقام فارسی) و حذف یک سؤال بی‌پاسخ نادرست |               | 13/15     | 8/8        |
| بعد از اصلاح یک expected و threshold 0.36                      |               | 14/15     | 8/8        |
| بعد از تبدیل ردیف جدول به جمله                                 | 15/15         | 15/15     | 8/8        |

Held-out: قبل از اصلاح جدول 2/3 و بعد از آن 3/3.

## محدودیت‌های شناخته‌شده (لطفاً بخوانید)

- Overfitting: threshold روی همان ۲۳ سؤال تنظیم شده است.
- Held-out کوچک: فقط ۳ سؤال است و راه‌حل جدول بعد از دیدن شکست یکی از آن‌ها نوشته شد. 3/3 نشانه‌ی اولیه است، نه اثبات.
- Threshold لایه‌ی ضعیفی است: فاصله‌ها روی هم می‌افتند (پاسخ‌دار 0.18 تا 0.34، بی‌پاسخ 0.26 تا 0.38). فقط ۱ از ۸ سؤال بی‌پاسخ را threshold متوقف کرد و بیشتر رد کردن‌ها کار پرامپت است.
- **table_sentences نیمه‌عمومی است**: فرض می‌کند ستون ۲ = ستون‌ها و ستون ۳ = نام تب. روی این سند فقط صفحه‌ی ۵ ردیف تولید کرد و روی جدول‌های دیگر ممکن است جمله‌ی بی‌معنی بسازد.
- فقط روی یک سند فارسی تست شده است.
- API احراز هویت ندارد و رمز پیش‌فرض دیتابیس در docker-compose.yml فقط برای اجرای محلی است.
- UI مربوط به Streamlit جزو تنظیمات Docker نیست.

## اجرای محلی

```bash
python -m venv venv
venv\Scripts\activate # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
echo GEMINI_API_KEY=your_key > .env
python build_index.py # prints: chunks indexed: 21
python -m uvicorn app.main:app --port 8000
streamlit run ui.py --server.port 8501
```
قبل از اجرای دوباره‌ی build_index.py سرور را ببندید (قفل Chroma).

## اجرا با Docker

```bash
echo GEMINI_API_KEY=your_key > .env
docker compose up --build -d
curl localhost:8000/health
```
image با torch فقط‌CPU ساخته می‌شود، ایندکس موقع build ساخته می‌شود و سرویس api لاگ‌ها را در PostgreSQL می‌ریزد (داده در volume به نام pgdata می‌ماند). روی GitHub Codespaces تأیید شد: build، /health، /ask با جواب و ارجاع، ثبت یک ردیف لاگ در PostgreSQL و ماندن ردیف بعد از docker compose down و up. روی Docker Desktop ویندوز تست نشده است.

</div>
