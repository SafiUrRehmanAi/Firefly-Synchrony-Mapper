import subprocess
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_VIDEO = Path("outputs/fireflies_processed.mp4")
OUTPUT_VIDEO = Path("outputs/fireflies_processed_web.mp4")


# ============================================================
# CONVERT TO H.264
# ============================================================

def convert_to_h264(input_path: Path, output_path: Path):

    if not input_path.exists():
        print(f"❌ Input video not found:")
        print(f"   {input_path}")
        return

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    command = [
        "ffmpeg",
        "-y",

        # Input
        "-i",
        str(input_path),

        # H.264 video
        "-c:v",
        "libx264",

        # Quality
        "-crf",
        "18",

        # Browser-compatible encoding
        "-preset",
        "medium",

        "-pix_fmt",
        "yuv420p",

        # Fast-start for web playback
        "-movflags",
        "+faststart",

        # No audio
        "-an",

        str(output_path),
    ]

    print("\n" + "=" * 60)
    print("✨ FIREFLY VIDEO CONVERTER")
    print("=" * 60)

    print(f"\nInput :  {input_path}")
    print(f"Output:  {output_path}")
    print("\nConverting to H.264...\n")

    try:

        subprocess.run(
            command,
            check=True
        )

        print("\n" + "=" * 60)
        print("✅ CONVERSION COMPLETE")
        print("=" * 60)

        print(f"\nWeb-ready video:")
        print(f"   {output_path}")

    except FileNotFoundError:

        print("\n❌ FFmpeg was not found.")
        print("\nInstall FFmpeg and make sure it is added to PATH.")

    except subprocess.CalledProcessError:

        print("\n❌ FFmpeg conversion failed.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    convert_to_h264(
        INPUT_VIDEO,
        OUTPUT_VIDEO
    )
