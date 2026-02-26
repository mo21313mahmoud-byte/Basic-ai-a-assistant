import cv2
import time
import threading
import pyttsx3
from ultralytics import YOLO

# --- إعدادات المشروع ---
MODEL_TYPE = 'yolov8n.pt'  # النسخة الخفيفة عشان السرعة
MIN_CONFIDENCE = 0.5       # نسبة التأكد من الجسم
SPEAK_DELAY = 2.5          # الوقت بين كل تنبيه والتاني عشان الزحمة

# تهيئة الصوت
speaker = pyttsx3.init()
speaker.setProperty('rate', 180)

def voice_alert(text):
    """ وظيفة فرعية للصوت عشان الكاميرا ما تهنجش """
    try:
        speaker.say(text)
        speaker.runAndWait()
    except:
        pass

def run_baser():
    # تحميل مخ الذكاء الاصطناعي
    model = YOLO(MODEL_TYPE)
    
    # تشغيل كاميرا الموبايل/اللابتوب
    video = cv2.VideoCapture(0)
    
    last_alert_time = 0
    
    print("--- Baser Project is Running... ---")

    while video.isOpened():
        success, img = video.read()
        if not success:
            break

        # تحليل الصورة (Detection)
        # verbose=False عشان ما يطلعش رغي كتير في الكود
        prediction = model.predict(img, conf=MIN_CONFIDENCE, verbose=False)

        for result in prediction:
            for box in result.boxes:
                # اسم الحاجة اللي الكاميرا شافتها
                label = model.names[int(box.cls[0])]
                
                # حساب حجم الحاجة في الشاشة (عشان نعرف هي قريبة ولا لأ)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w, h = x2 - x1, y2 - y1
                area_ratio = (w * h) / (img.shape[0] * img.shape[1])

                current_time = time.time()
                
                # لو الحاجة قريبة (واخدة مساحة) والوقت مناسب للتنبيه
                if area_ratio > 0.20 and (current_time - last_alert_time) > SPEAK_DELAY:
                    
                    # تخصيص الرسائل حسب نوع الجسم
                    if label in ['car', 'truck', 'bus', 'motorcycle']:
                        msg = "خلي بالك، فيه عربية قربت"
                    elif label == 'person':
                        msg = "فيه حد قدامك"
                    elif label in ['bench', 'fire hydrant', 'stop sign']:
                        msg = "فيه عائق قدامك"
                    else:
                        msg = f"قدامك {label}"
                    
                    # تشغيل التنبيه في الخلفية
                    threading.Thread(target=voice_alert, args=(msg,)).start()
                    last_alert_time = current_time

        # عرض الكاميرا (للمعاينة فقط)
        cv2.imshow('Baser - Eye View', img)

        # الخروج لو دوست على حرف الـ q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_baser()
