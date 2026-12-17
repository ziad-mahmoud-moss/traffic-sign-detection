from pathlib import Path
from tempfile import TemporaryDirectory
import math
import subprocess
import time

import cv2
import imageio_ffmpeg


def process_video(video_bytes, suffix, predict_frame, max_seconds, on_progress=None):
    """Annotate consecutive frames and retain source audio in the exported clip."""
    with TemporaryDirectory(prefix="traffic_signs_") as folder:
        folder = Path(folder)
        source = folder / ("source" + suffix)
        raw_output = folder / "annotated.mp4"
        playable_output = folder / "result.mp4"
        source.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(source))
        writer = None
        rows = []
        prediction_times = []
        processed = 0
        try:
            if not capture.isOpened():
                raise ValueError("The video could not be opened. Try an MP4 file.")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("This video has no readable frame rate. Convert it to MP4 first.")
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            limit = max(1, int(max_seconds * fps))
            if total > 0:
                limit = min(limit, total)
            started = time.perf_counter()
            while processed < limit:
                ok, frame = capture.read()
                if not ok:
                    break
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(raw_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise RuntimeError("Could not create the output video.")
                annotated, detections, elapsed = predict_frame(frame)
                writer.write(annotated)
                prediction_times.append(elapsed)
                for detection in detections:
                    rows.append({"frame": processed, "time_seconds": processed / fps, **detection})
                processed += 1
                if on_progress is not None and (processed == 1 or processed % 10 == 0):
                    on_progress(processed / limit, annotated)
            processing_seconds = time.perf_counter() - started
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if not processed:
            raise ValueError("No video frames could be read.")
        duration = processed / fps
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_output), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", f"{duration:.8f}",
            "-movflags", "+faststart", str(playable_output),
        ]
        encoded = subprocess.run(command, capture_output=True, timeout=180)
        if encoded.returncode:
            message = encoded.stderr.decode(errors="replace")[-1500:]
            raise RuntimeError("Video encoding failed: " + message)
        return {
            "video": playable_output.read_bytes(),
            "detections": rows,
            "frames": processed,
            "duration": duration,
            "source_fps": fps,
            "processing_fps": processed / processing_seconds,
            "mean_prediction_ms": sum(prediction_times) / len(prediction_times) * 1000,
        }
