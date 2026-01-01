import cv2
from deepface import DeepFace
import numpy as np
import time
import json

def safe_slice(img, x, y, w, h):
    h_img, w_img = img.shape[:2]
    x1 = max(0, int(x)); y1 = max(0, int(y))
    x2 = min(w_img, x1 + max(1, int(w))); y2 = min(h_img, y1 + max(1, int(h)))
    return img[y1:y2, x1:x2], (x1, y1, x2 - x1, y2 - y1)

def main(camera_index=0, frame_interval=30, model_name="Facenet", detector_backend="retinaface"):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try: 
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    model = DeepFace.build_model(model_name)
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            display = frame.copy()
            if frame_count % frame_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    analysis = DeepFace.analyze(
                        rgb,
                        actions=["age", "gender", "emotion", "race"],
                        detector_backend=detector_backend,
                        enforce_detection=False
                    )
                except Exception:
                    analysis = None

                if analysis:
                    # DeepFace.analyze sometimes returns list (multi-face) or dict (single-face)
                    info = analysis[0] if isinstance(analysis, list) else analysis
                    region = info.get("region", {})
                    face_img, (x, y, w, h) = safe_slice(rgb, region.get("x", 0), region.get("y", 0), region.get("w", 0), region.get("h", 0))

                    # compute embedding (as list of floats)
                    try:
                        embedding = DeepFace.represent(
                            face_img,
                            model_name=model_name,
                            model=model,
                            enforce_detection=False,
                            detector_backend=detector_backend
                        )
                    except Exception:
                        embedding = None

                    # draw box + overlay text
                    if w > 0 and h > 0:
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

                    label = f"{info.get('age','?')} {info.get('gender','')}"
                    cv2.putText(display, label, (x, max(y - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # print or save extracted data

                    # print({
                    #     "age": info.get("age"),
                    #     "gender": info.get("gender"),
                    #     "emotion": info.get("dominant_emotion") or info.get("emotion"),
                    #     "race": info.get("dominant_race") or info.get("race"),
                    #     "embedding_len": len(embedding) if embedding else None,
                    #     "timestamp": time.time()
                    # })
                    print(json.dumps(info, indent=2, default=str))

            frame_count += 1
            cv2.imshow("DeepFace Webcam", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()