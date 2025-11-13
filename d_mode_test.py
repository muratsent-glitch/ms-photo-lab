from PIL import Image
from test_adjustments import apply_underwater_d_mode

INPUT_PATH = "input.jpg"
OUTPUT_PATH = "output_dmode.jpg"

img = Image.open(INPUT_PATH).convert("RGB")

result = apply_underwater_d_mode(
    img,
    depth_level=14.0,
    red_restore=1.3,
    blue_green_balance=-0.2
)

result.save(OUTPUT_PATH)

print("D-Modu uygulandı! Çıktı:", OUTPUT_PATH)
