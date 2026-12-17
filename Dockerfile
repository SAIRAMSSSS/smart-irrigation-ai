FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN make -C c_engine all

ENV PORT=5000
EXPOSE 5000

CMD ["sh", "-c", "python server.py --host 0.0.0.0 --port ${PORT:-5000}"]
