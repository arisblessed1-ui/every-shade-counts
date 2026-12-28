"""
jaundice_tools.py
=================
All the "brain" code for the Every Shade Counts jaundice screener.

The Colab notebook and the website (app.py) both use this one file,
so the math only has to be written once.

What is in here, in the order the app uses it:
  1. The card layout (where every square and marker sits)
  2. make_card()            draws the printable calibration card
  3. load_image()           opens a photo from a phone
  4. find_card()            finds the card in the photo and flattens it
  5. sample_squares()       reads the color of each square
     sample_skin()          reads the color of the skin in the window
  6. fit_color_correction() works out how the light changed the colors
     apply_correction()     undoes that change
  7. rgb_to_lab()           turns red/green/blue into L (lightness),
                            a (redness) and b (yellowness)
  8. measure_photo()        does steps 4 to 7 in one go
  9. fit_model() / predict_drops() / decide()
                            turn the numbers into a jaundice level and advice
"""

import json
import re

import cv2                      # OpenCV: reads images, finds the markers
import numpy as np              # NumPy: fast math on lists of numbers
from PIL import Image, ImageOps # Pillow: opens phone photos correctly

# Some iPhones save photos as HEIC instead of JPG. This extra library lets
# Pillow open them. If it is not installed, we simply skip it.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# 1. CARD LAYOUT
# ---------------------------------------------------------------------------
# Every size is in millimetres. The card is drawn at 10 pixels per mm,
# which is 254 dots per inch, so it prints at the exact real size.

PX_PER_MM = 10
CARD_W_MM = 152           # 6 inches wide
CARD_H_MM = 102           # about 4 inches tall
CARD_W = CARD_W_MM * PX_PER_MM   # width of the flattened card in pixels
CARD_H = CARD_H_MM * PX_PER_MM   # height of the flattened card in pixels

# The four black-and-white corner markers (called ArUco markers).
# Each one has a number (id) so the code knows which corner is which,
# even if the photo is upside down.
MARKER_MM = 15            # each marker is 15 mm square
MARKER_MARGIN_MM = 4      # gap between the marker and the card edge
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# The colored squares sit in a grid of 5 columns and 3 rows.
SQUARE_MM = 18            # each square is 18 mm wide
GAP_MM = 2                # 2 mm of white between squares
GRID_X0_MM = 27           # left edge of the grid
GRID_Y0_MM = 22           # top edge of the grid
WINDOW_CELL = (2, 1)      # (column, row) of the hole the skin shows through

# The 14 squares: name, (column, row), and the color we ASK the printer for.
# The printer will not print these exactly, which is why you measure the
# real printed colors later (Part D of the guide).
# Skin tone colors are approximations of Monk Skin Tone Scale shades
# 2, 4, 6, 8 and 10. Swap in Google's official values if you like.
SQUARES = [
    ("white",          (0, 0), (243, 243, 243)),
    ("light gray",     (1, 0), (200, 200, 200)),
    ("mid gray",       (2, 0), (140, 140, 140)),
    ("dark gray",      (3, 0), (80, 80, 80)),
    ("black",          (4, 0), (30, 30, 30)),
    ("pale yellow",    (0, 1), (250, 240, 170)),
    ("medium yellow",  (1, 1), (240, 210, 90)),
    ("strong yellow",  (3, 1), (215, 165, 30)),
    ("pinkish red",    (4, 1), (205, 95, 100)),
    ("skin Monk 2",    (0, 2), (243, 231, 219)),
    ("skin Monk 4",    (1, 2), (234, 218, 186)),
    ("skin Monk 6",    (2, 2), (160, 126, 86)),
    ("skin Monk 8",    (3, 2), (96, 65, 52)),
    ("skin Monk 10",   (4, 2), (41, 36, 32)),
]
SQUARE_NAMES = [s[0] for s in SQUARES]

# The colors we designed. Until you measure your real printed card,
# the code uses these as the "true" colors.
DESIGN_COLORS = np.array([s[2] for s in SQUARES], dtype=float)


def cell_box(col, row):
    """Return the (left, top, right, bottom) pixel box of one grid cell."""
    pitch = SQUARE_MM + GAP_MM
    left = (GRID_X0_MM + col * pitch) * PX_PER_MM
    top = (GRID_Y0_MM + row * pitch) * PX_PER_MM
    size = SQUARE_MM * PX_PER_MM
    return left, top, left + size, top + size


def marker_outer_corners_mm():
    """Where the OUTER corner of each marker sits on the card, in mm.

    Marker 0 = top left, 1 = top right, 2 = bottom right, 3 = bottom left.
    """
    m = MARKER_MARGIN_MM
    return np.array([
        [m, m],                          # top-left corner of marker 0
        [CARD_W_MM - m, m],              # top-right corner of marker 1
        [CARD_W_MM - m, CARD_H_MM - m],  # bottom-right corner of marker 2
        [m, CARD_H_MM - m],              # bottom-left corner of marker 3
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. DRAW THE PRINTABLE CARD
# ---------------------------------------------------------------------------

def make_card(png_path="calibration_card.png", pdf_path="calibration_card.pdf"):
    """Draw the calibration card and save it as a PNG and a print-ready PDF."""
    # Start with a plain white card. Images are stored as rows x columns x 3.
    card = np.full((CARD_H, CARD_W, 3), 255, dtype=np.uint8)

    # Thin black frame around the edge (1 mm in from the edge).
    cv2.rectangle(card, (10, 10), (CARD_W - 11, CARD_H - 11), (0, 0, 0), 3)

    # Draw the four corner markers.
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    size_px = MARKER_MM * PX_PER_MM
    for marker_id, (x_mm, y_mm) in enumerate(marker_outer_corners_mm()):
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
        marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2RGB)
        # Work out the top-left pixel of this marker from its outer corner.
        x = int(x_mm * PX_PER_MM) - (size_px if marker_id in (1, 2) else 0)
        y = int(y_mm * PX_PER_MM) - (size_px if marker_id in (2, 3) else 0)
        card[y:y + size_px, x:x + size_px] = marker

    # Draw the colored squares.
    for name, (col, row), color in SQUARES:
        l, t, r, b = cell_box(col, row)
        card[t:b, l:r] = color

    # Draw a dashed cut line where the window hole goes.
    l, t, r, b = cell_box(*WINDOW_CELL)
    for i in range(l, r, 20):
        cv2.line(card, (i, t), (min(i + 10, r), t), (120, 120, 120), 2)
        cv2.line(card, (i, b), (min(i + 10, r), b), (120, 120, 120), 2)
    for j in range(t, b, 20):
        cv2.line(card, (l, j), (l, min(j + 10, b)), (120, 120, 120), 2)
        cv2.line(card, (r, j), (r, min(j + 10, b)), (120, 120, 120), 2)
    cv2.putText(card, "CUT OUT", (l + 28, t + 98), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (120, 120, 120), 2)

    # Small label along the bottom.
    cv2.putText(card, "Every Shade Counts card v1   print at 100%",
                (300, 920), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 90, 90), 2)

    # Save. resolution=254 tells the PDF the card is 10 pixels per mm,
    # so it prints at exactly 6 inches wide when printed at 100%.
    img = Image.fromarray(card)
    img.save(png_path)
    img.save(pdf_path, resolution=254.0)
    return card


# ---------------------------------------------------------------------------
# 3. OPEN A PHOTO
# ---------------------------------------------------------------------------

def load_image(path_or_file):
    """Open a photo (JPG, PNG or HEIC) and return it as an RGB NumPy array.

    exif_transpose turns the photo the right way up, because phones often
    save photos sideways with a note saying "rotate me".
    """
    img = Image.open(path_or_file)
    img = ImageOps.exif_transpose(img)
    return np.array(img.convert("RGB"))


# ---------------------------------------------------------------------------
# 4. FIND THE CARD AND FLATTEN IT
# ---------------------------------------------------------------------------

def find_card(rgb):
    """Find the 4 markers, then stretch the card so it looks flat and square-on.

    Returns the flattened card as an image exactly CARD_W x CARD_H pixels,
    so every square is always in the same place.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        raise ValueError("No markers found. Make sure the whole card is in the "
                         "photo, in focus, and not covered by fingers.")
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}
    missing = [i for i in range(4) if i not in found]
    if missing:
        raise ValueError(f"Could not see corner marker(s) {missing}. Make sure "
                         "all four corners of the card are in the photo.")

    # For marker k, its corner number k is the card's outer corner
    # (marker 0 uses its top-left, marker 1 its top-right, and so on).
    photo_points = np.array([found[k][k] for k in range(4)], dtype=np.float32)
    card_points = marker_outer_corners_mm() * PX_PER_MM

    # A "homography" is the math that un-tilts a flat object in a photo.
    H = cv2.getPerspectiveTransform(photo_points, card_points)
    flat = cv2.warpPerspective(rgb, H, (CARD_W, CARD_H))
    return flat


# ---------------------------------------------------------------------------
# 5. READ THE COLORS
# ---------------------------------------------------------------------------

def _middle_of_box(flat, box, keep=0.5):
    """Median color of the middle part of a box.

    We skip the edges (they can be blurry or mixed with white), and use the
    median instead of the average so one shiny spot does not throw it off.
    """
    l, t, r, b = box
    w, h = r - l, b - t
    dl, dt = int(w * (1 - keep) / 2), int(h * (1 - keep) / 2)
    patch = flat[t + dt:b - dt, l + dl:r - dl].reshape(-1, 3)
    return np.median(patch, axis=0)


def sample_squares(flat):
    """Return a 14 x 3 array: the red, green, blue color of every square."""
    return np.array([_middle_of_box(flat, cell_box(c, r)) for _, (c, r), _ in SQUARES])


def sample_skin(flat):
    """Return the red, green, blue color of the skin showing through the window."""
    return _middle_of_box(flat, cell_box(*WINDOW_CELL), keep=0.6)


# ---------------------------------------------------------------------------
# 6. COLOR CORRECTION
# ---------------------------------------------------------------------------
# Cameras store colors "squashed" (called gamma), because that matches how
# eyes see. Light mixes in the unsquashed (linear) numbers, so we unsquash,
# do the correction math, then squash back.

def srgb_to_linear(rgb255):
    """Turn camera numbers (0 to 255) into linear light amounts (0 to 1)."""
    c = np.asarray(rgb255, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin):
    """Turn linear light amounts (0 to 1) back into camera numbers (0 to 255)."""
    c = np.clip(lin, 0, 1)
    out = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return out * 255.0


def fit_color_correction(measured, reference):
    """Work out the 3 x 3 correction matrix.

    measured  = how the 14 squares look in this photo
    reference = how the 14 squares truly look
    We find the matrix M that best turns measured into reference
    ("least squares" means: the smallest total mistake over all squares).
    """
    A = srgb_to_linear(measured)
    B = srgb_to_linear(reference)
    M, *_ = np.linalg.lstsq(A, B, rcond=None)
    return M


def apply_correction(rgb, M):
    """Apply the correction matrix to one color, a list of colors, or a whole image."""
    rgb = np.asarray(rgb, dtype=float)
    shape = rgb.shape
    lin = srgb_to_linear(rgb.reshape(-1, 3)) @ M
    return linear_to_srgb(lin).reshape(shape)


# ---------------------------------------------------------------------------
# 7. RED/GREEN/BLUE TO LAB
# ---------------------------------------------------------------------------

def rgb_to_lab(rgb255):
    """Convert colors to LAB.

    L = lightness (0 black to 100 white)  -> skin tone
    a = red (+) vs green (-)              -> blood
    b = yellow (+) vs blue (-)            -> jaundice
    Uses the standard CIE formula with D65 (daylight) white.
    """
    lin = srgb_to_linear(np.atleast_2d(rgb255))
    to_xyz = np.array([[0.4124, 0.3576, 0.1805],
                       [0.2126, 0.7152, 0.0722],
                       [0.0193, 0.1192, 0.9505]])
    xyz = lin @ to_xyz.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])   # compare to daylight white
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=1)


# ---------------------------------------------------------------------------
# 8. EVERYTHING FOR ONE PHOTO
# ---------------------------------------------------------------------------

def measure_photo(rgb, reference=DESIGN_COLORS):
    """Run one photo through the whole pipeline and return all the numbers."""
    flat = find_card(rgb)
    squares = sample_squares(flat)
    M = fit_color_correction(squares, reference)
    skin_raw = sample_skin(flat)
    skin_fixed = apply_correction(skin_raw, M)
    L_raw, a_raw, b_raw = rgb_to_lab(skin_raw)[0]
    L, a, b = rgb_to_lab(skin_fixed)[0]

    # How well did the correction work? Average color error of the squares
    # after correcting (in LAB units, under about 3 is very good).
    fixed_squares = apply_correction(squares, M)
    card_error = float(np.mean(np.linalg.norm(
        rgb_to_lab(fixed_squares) - rgb_to_lab(reference), axis=1)))

    return {
        "flat": flat, "squares": squares, "M": M,
        "skin_raw": skin_raw, "skin_fixed": skin_fixed,
        "L_raw": L_raw, "a_raw": a_raw, "b_raw": b_raw,
        "L": L, "a": a, "b": b, "card_error": card_error,
    }


# ---------------------------------------------------------------------------
# REFERENCE (TRUE) COLORS OF YOUR PRINTED CARD
# ---------------------------------------------------------------------------

def make_reference(images):
    """Average the squares from several reference photos (Part D of the guide)."""
    all_squares = [sample_squares(find_card(img)) for img in images]
    return np.mean(all_squares, axis=0)


def save_reference(reference, path="reference.json"):
    with open(path, "w") as f:
        json.dump({"squares": SQUARE_NAMES, "rgb": np.round(reference, 2).tolist()}, f, indent=2)


def load_reference(path="reference.json"):
    with open(path) as f:
        return np.array(json.load(f)["rgb"], dtype=float)


# ---------------------------------------------------------------------------
# PHOTO FILE NAMES
# ---------------------------------------------------------------------------
# Name every phantom photo like:  T3_D4_LED_A_01.jpg
#   T3   = skin tone level 3        D4  = 4 drops of yellow dye
#   LED  = light type               A   = phone A      01 = photo number

NAME_PATTERN = re.compile(r"T(\d+)_D(\d+(?:\.\d+)?)_([A-Za-z]+)_([A-Za-z0-9]+)_(\d+)")


def parse_filename(name):
    """Read tone, drops, light, phone and photo number out of a file name."""
    m = NAME_PATTERN.search(name)
    if not m:
        return None
    return {"tone": int(m.group(1)), "drops": float(m.group(2)),
            "light": m.group(3), "phone": m.group(4), "rep": int(m.group(5))}


# ---------------------------------------------------------------------------
# 9. FROM NUMBERS TO A JAUNDICE LEVEL
# ---------------------------------------------------------------------------
# The model is:  drops = c0 + c1*b + c2*L + c3*b*L
# In words: yellowness (b) tells us the amount, and lightness (L) adjusts
# the answer for skin tone. The b*L part lets the "slope" of the line be
# different for darker and lighter skin, which handles in-between tones.

def _features(b, L):
    b, L = np.asarray(b, dtype=float), np.asarray(L, dtype=float)
    return np.stack([np.ones_like(b), b, L, b * L], axis=-1)


def fit_model(b, L, drops):
    """Find the 4 numbers (coefficients) that best predict drops from b and L."""
    coefs, *_ = np.linalg.lstsq(_features(b, L), np.asarray(drops, dtype=float), rcond=None)
    return coefs


def predict_drops(coefs, b, L):
    """Use the model to estimate drops of dye. Never below zero."""
    return np.maximum(_features(b, L) @ coefs, 0)


def decide(drops, monitor_at=2.0, doctor_at=4.0):
    """Turn an amount into advice. Change the cutoffs to match your phantoms."""
    if drops < monitor_at:
        return "Low"
    if drops < doctor_at:
        return "Monitor"
    return "See a doctor now"


def save_model(coefs, path="model.json", monitor_at=2.0, doctor_at=4.0, note=""):
    with open(path, "w") as f:
        json.dump({"coefs": list(map(float, coefs)), "monitor_at": monitor_at,
                   "doctor_at": doctor_at, "note": note}, f, indent=2)


def load_model(path="model.json"):
    with open(path) as f:
        return json.load(f)
