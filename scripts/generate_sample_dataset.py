import os
import sys
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


CLASSES = [
    "tulsi",
    "neem",
    "aloe_vera",
    "ashwagandha",
    "mint",
    "brahmi",
    "giloy",
    "moringa",
    "amla",
    "curry_leaf",
    "turmeric",
    "ginger"
]

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
SPLITS = {
    "train": 25,
    "validation": 6,
    "test": 6
}

IMAGE_SIZE = (224, 224)

def create_background(img_size):
    bg_types = ['soil', 'stone', 'wooden_table', 'garden_green', 'white_lab']
    bg_choice = random.choice(bg_types)
    width, height = img_size
    img = Image.new('RGB', img_size)
    pixels = np.zeros((height, width, 3), dtype=np.uint8)

    if bg_choice == 'soil':
        base_color = np.array([65, 45, 25])
        noise = np.random.randint(-15, 15, (height, width, 3))
        pixels = np.clip(base_color + noise, 0, 255).astype(np.uint8)
    elif bg_choice == 'stone':
        base_color = np.array([120, 120, 120])
        noise = np.random.randint(-25, 25, (height, width, 3))
        pixels = np.clip(base_color + noise, 0, 255).astype(np.uint8)
    elif bg_choice == 'wooden_table':
        base_color = np.array([140, 85, 45])
        noise = np.random.randint(-12, 12, (height, width, 3))
        pixels = np.clip(base_color + noise, 0, 255).astype(np.uint8)
    elif bg_choice == 'garden_green':
        base_color = np.array([35, 75, 30])
        noise = np.random.randint(-20, 20, (height, width, 3))
        pixels = np.clip(base_color + noise, 0, 255).astype(np.uint8)
    else: # white_lab
        base_color = np.array([235, 238, 240])
        noise = np.random.randint(-8, 8, (height, width, 3))
        pixels = np.clip(base_color + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(pixels)
    return img

def draw_plant_features(draw, class_name, img_size):
    cx, cy = img_size[0] // 2, img_size[1] // 2
    
    if class_name == "tulsi":
        # Deep green leaves with dark violet/purple veins & stem
        stem_color = (70, 30, 80)
        leaf_color = (25, 100, 45)
        vein_color = (80, 40, 90)
        draw.line([cx, cy + 80, cx, cy - 60], fill=stem_color, width=6)
        for i in range(-50, 50, 25):
            angle = random.uniform(-0.6, 0.6)
            lx = cx + int(45 * math.cos(angle))
            ly = cy + i + int(15 * math.sin(angle))
            draw.ellipse([lx - 22, ly - 14, lx + 22, ly + 14], fill=leaf_color, outline=(15, 60, 25), width=2)
            draw.line([cx, cy + i, lx, ly], fill=vein_color, width=2)
            
    elif class_name == "neem":
        # Serrated narrow leaves on opposite branches
        stem_color = (55, 85, 35)
        leaf_color = (40, 140, 50)
        draw.line([cx - 70, cy + 70, cx + 70, cy - 70], fill=stem_color, width=4)
        for t in np.linspace(-60, 60, 8):
            px = cx + t
            py = cy - t
            draw.polygon([(px-25, py-10), (px-5, py-20), (px+10, py-5)], fill=leaf_color)
            draw.polygon([(px+25, py+10), (px+5, py+20), (px-10, py+5)], fill=leaf_color)

    elif class_name == "aloe_vera":
        # Fleshy triangular thick succulent leaves with white spots & spiny edges
        base_color = (50, 160, 90)
        spine_color = (220, 235, 200)
        for angle_deg in range(0, 360, 45):
            rad = math.radians(angle_deg + random.uniform(-10, 10))
            ex = cx + int(85 * math.cos(rad))
            ey = cy + int(85 * math.sin(rad))
            perp = rad + math.pi/2
            bx1 = cx + int(18 * math.cos(perp))
            by1 = cy + int(18 * math.sin(perp))
            bx2 = cx - int(18 * math.cos(perp))
            by2 = cy - int(18 * math.sin(perp))
            draw.polygon([(bx1, by1), (ex, ey), (bx2, by2)], fill=base_color, outline=(30, 110, 60))
            # Spines
            for s in range(3):
                sx = cx + int((30 + s*20) * math.cos(rad))
                sy = cy + int((30 + s*20) * math.sin(rad))
                draw.ellipse([sx-2, sy-2, sx+2, sy+2], fill=spine_color)

    elif class_name == "ashwagandha":
        # Oval dull leaves + small bright orange-red berries in husk
        leaf_color = (75, 120, 65)
        berry_color = (225, 70, 30)
        for offset_y in [-40, -10, 20, 50]:
            draw.ellipse([cx - 40, cy + offset_y - 20, cx + 40, cy + offset_y + 20], fill=leaf_color, outline=(40, 80, 35))
        for bx, by in [(cx-15, cy-5), (cx+15, cy+15), (cx, cy+45)]:
            draw.ellipse([bx-10, by-10, bx+10, by+10], fill=berry_color, outline=(150, 40, 10), width=2)

    elif class_name == "mint":
        # Bright green oval serrated textured leaf pair with crinkled veins
        leaf_color = (45, 185, 75)
        vein_color = (20, 110, 40)
        draw.ellipse([cx - 55, cy - 35, cx + 55, cy + 35], fill=leaf_color, outline=(20, 130, 50), width=3)
        for vx in range(-40, 50, 15):
            draw.line([cx + vx, cy - 25, cx + vx + 5, cy + 25], fill=vein_color, width=2)

    elif class_name == "brahmi":
        # Kidney/fan shaped small thick green leaves floating/creeping
        leaf_color = (60, 175, 80)
        for offset_x, offset_y in [(-35, -30), (25, -20), (-20, 25), (35, 30), (0, 0)]:
            bx, by = cx + offset_x, cy + offset_y
            draw.chord([bx - 28, by - 28, bx + 28, by + 28], start=45, end=315, fill=leaf_color, outline=(20, 100, 40), width=2)

    elif class_name == "giloy":
        # Heart-shaped wide green leaves with palmate veins
        leaf_color = (55, 165, 70)
        vein_color = (180, 220, 160)
        # Heart shape polynomial / polygon
        pts = []
        for t in np.linspace(0, 2*math.pi, 40):
            x = 16 * (math.sin(t) ** 3)
            y = -(13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
            pts.append((cx + int(x * 3.8), cy + int(y * 3.8)))
        draw.polygon(pts, fill=leaf_color, outline=(25, 95, 35), width=3)
        for px, py in pts[::8]:
            draw.line([cx, cy, px, py], fill=vein_color, width=2)

    elif class_name == "moringa":
        # Compound feathery small round leaflets
        leaf_color = (65, 160, 55)
        draw.line([cx - 70, cy + 70, cx + 70, cy - 70], fill=(70, 110, 45), width=3)
        for step in range(-50, 60, 18):
            lx = cx + step
            ly = cy - step
            draw.ellipse([lx - 12, ly - 22, lx + 12, ly - 2], fill=leaf_color)
            draw.ellipse([lx + 2, ly + 2, lx + 22, ly + 22], fill=leaf_color)

    elif class_name == "amla":
        # Round yellowish-green segmented berries with subtle stripe lines
        amla_color = (175, 215, 70)
        stripe_color = (130, 175, 40)
        for ox, oy in [(-30, 0), (30, -20), (10, 35)]:
            bx, by = cx + ox, cy + oy
            draw.ellipse([bx - 32, by - 32, bx + 32, by + 32], fill=amla_color, outline=(100, 140, 30), width=3)
            for deg in range(0, 360, 60):
                rad = math.radians(deg)
                draw.line([bx, by, bx + int(30 * math.cos(rad)), by + int(30 * math.sin(rad))], fill=stripe_color, width=2)

    elif class_name == "curry_leaf":
        # Dark glossy lanceolate leaflets on central stalk
        leaf_color = (15, 95, 35)
        draw.line([cx, cy + 80, cx, cy - 80], fill=(45, 75, 30), width=4)
        for y in range(-60, 70, 22):
            draw.polygon([(cx, cy + y), (cx - 45, cy + y - 10), (cx - 10, cy + y + 8)], fill=leaf_color)
            draw.polygon([(cx, cy + y), (cx + 45, cy + y - 10), (cx + 10, cy + y + 8)], fill=leaf_color)

    elif class_name == "turmeric":
        # Raw golden orange/deep yellow rhizome with textured brown rings
        skin_color = (150, 95, 40)
        flesh_color = (240, 140, 15)
        draw.ellipse([cx - 65, cy - 35, cx + 65, cy + 35], fill=skin_color, outline=(90, 50, 20), width=3)
        draw.ellipse([cx - 40, cy - 22, cx + 40, cy + 22], fill=flesh_color)
        for rx in range(-45, 50, 15):
            draw.arc([cx + rx - 10, cy - 30, cx + rx + 10, cy + 30], start=90, end=270, fill=(110, 65, 25), width=2)

    elif class_name == "ginger":
        # Knobby branched beige/tan raw ginger rhizome with fibrous rings
        skin_color = (195, 160, 110)
        flesh_color = (225, 205, 150)
        draw.ellipse([cx - 70, cy - 30, cx + 20, cy + 30], fill=skin_color, outline=(130, 100, 60), width=3)
        draw.ellipse([cx - 10, cy - 50, cx + 60, cy + 10], fill=skin_color, outline=(130, 100, 60), width=3)
        draw.ellipse([cx + 10, cy + 0, cx + 70, cy + 55], fill=skin_color, outline=(130, 100, 60), width=3)
        draw.ellipse([cx - 40, cy - 15, cx - 10, cy + 15], fill=flesh_color)
        for ring in [-50, -25, 0, 25, 50]:
            draw.line([cx + ring, cy - 20, cx + ring + 5, cy + 20], fill=(150, 120, 80), width=2)

def generate_dataset():
    print("🌿 Generating Medicinal Plant & Raw Material Sample Dataset...")
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    total_generated = 0
    for split, count in SPLITS.items():
        split_dir = os.path.join(DATASET_DIR, split)
        os.makedirs(split_dir, exist_ok=True)
        
        for cls in CLASSES:
            cls_dir = os.path.join(split_dir, cls)
            os.makedirs(cls_dir, exist_ok=True)
            
            for i in range(count):
                img = create_background(IMAGE_SIZE)
                draw = ImageDraw.Draw(img)
                draw_plant_features(draw, cls, IMAGE_SIZE)
                
                # Apply subtle blur and noise variation
                if random.random() > 0.5:
                    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
                
                img_path = os.path.join(cls_dir, f"{cls}_{i}.png")
                img.save(img_path)
                total_generated += 1
                
    print(f"✅ Generated {total_generated} images across 12 classes in '{DATASET_DIR}'.")

if __name__ == "__main__":
    generate_dataset()
