"""Run Vet-IA on the live Enersight viewport and show detections in a new window.

Start Enersight's live view, run this script, then select only the microscope
image area in the selection window. Press R to start/stop MP4 recording and Q
or Esc in the results window to stop.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect Vet-IA leukocyte classes in the Enersight live viewport."
    )
    parser.add_argument("--conf", type=float, default=0.30, help="Minimum confidence (default: 0.30).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    return parser.parse_args()


def main():
    args = parse_args()
    app_dir = Path(__file__).resolve().parent
    model_path = app_dir / "best.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Não encontrei o modelo: {model_path}")

    print("Carregando best.pt...")
    model = YOLO(str(model_path))
    print("Deixe o Enersight com a imagem AO VIVO visível.")
    print("Na próxima janela, selecione somente a imagem do microscópio e pressione ENTER.")

    screenshot = np.array(ImageGrab.grab().convert("RGB"))
    preview = cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)
    roi = cv2.selectROI(
        "Selecione a imagem ao vivo do Enersight",
        preview,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyWindow("Selecione a imagem ao vivo do Enersight")

    x, y, width, height = [int(value) for value in roi]
    if width == 0 or height == 0:
        print("Nenhuma área foi selecionada. Encerrando.")
        return

    capture_box = (x, y, x + width, y + height)
    window_name = "Vet-IA · Inferência ao vivo (Q para sair)"
    fps = 0.0
    writer = None
    print("Inferência ao vivo iniciada. Mantenha a janela de resultado fora da área selecionada.")
    print("Pressione R para gravar/parar a gravação em MP4; Q ou Esc para encerrar.")

    try:
        while True:
            started = time.perf_counter()
            image = ImageGrab.grab(bbox=capture_box).convert("RGB")
            result = model.predict(
                source=image,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )[0]

            annotated = result.plot()  # Ultralytics returns a BGR NumPy image.
            elapsed = max(time.perf_counter() - started, 1e-6)
            instantaneous_fps = 1.0 / elapsed
            fps = instantaneous_fps if fps == 0.0 else 0.85 * fps + 0.15 * instantaneous_fps
            detection_count = len(result.boxes) if result.boxes is not None else 0
            cv2.putText(
                annotated,
                f"{fps:.1f} FPS  |  {detection_count} caixas  |  conf {args.conf:.2f}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if writer is not None:
                cv2.putText(
                    annotated,
                    "REC",
                    (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(annotated)
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                if writer is None:
                    output_dir = Path.home() / "Videos" / "Vet-IA"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    output_path = output_dir / f"vetia-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
                    video_fps = max(1.0, min(fps, 30.0))
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        video_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        raise RuntimeError("Não foi possível iniciar a gravação MP4 com o codec disponível.")
                    print(f"Gravando a inferência em: {output_path} ({video_fps:.1f} FPS)")
                else:
                    writer.release()
                    writer = None
                    print("Gravação finalizada.")
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
