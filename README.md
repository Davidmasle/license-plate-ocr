# License Plate Detection + OCR

Проект для распознавания автомобильных номерных знаков с использованием YOLOv8 и OCR на Python. Реализован REST API на Flask для отправки изображений и получения текста с номеров.

## Функции

- Детекция автомобильных номеров с помощью YOLOv8
- Распознавание текста с помощью Tesseract/OCR
- REST API для интеграции с другими сервисами
- Возвращает координаты рамок, текст и оценку уверенности

## Требования

- Python 3.12+
- Виртуальное окружение (`venv`)
- Модель детекции YOLOv8 (`LP-detection.pt`)

## Установка

1. Клонируем репозиторий:

```bash
git clone https://github.com/Davidmasle/license-plate-ocr.git
cd license-plate-ocr
```
```bash
python -m venv venv
source venv/bin/activate
```
```bash
pip install -r requirements.txt
```


2. Запуск сервера
```bash
python app.py
```

Использование API
Отправка изображения на распознавание
```bash
curl -X POST http://127.0.0.1:5000/detect \
  -F "image=@/путь/к/твоему/image.jpg"
```
Ответ:
```bash
{
  "plates": [
    {
      "plate_text": "НЗ51ВМ97",
      "raw_text": "НЗ51ВМ97",
      "confidence": 0.95,
      "bbox": [120, 340, 380, 410]
    }
  ]
}
```
