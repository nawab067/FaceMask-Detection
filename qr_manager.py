"""
qr_manager.py
Generates Student QR Code PNGs, builds Student Card PNGs, uploads cards to a
Supabase Storage bucket (configured via .env), and decodes scanned QR codes (@staticmethod).
"""

from datetime import datetime
import csv
import json
import os
import re
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
import qrcode
import requests
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")
SCANNED_CARDS_DIR = os.path.join(BASE_DIR, "attendance", "cards")
ATTENDANCE_CSV = os.path.join(BASE_DIR, "attendance", "attendance.csv")


class QRManager:
    detector = cv2.QRCodeDetector()

    @staticmethod
    def _clean_id(student_id):
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(student_id).strip())
        return cleaned or "student"

    @staticmethod
    def load_env():
        """Read SUPABASE_URL, SUPABASE_KEY, and SUPABASE_BUCKET from .env."""
        env_values = {}
        if os.path.exists(ENV_FILE):
            try:
                with open(ENV_FILE, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        key, val = line.split("=", 1)
                        env_values[key.strip()] = val.strip().strip('"').strip("'")
            except Exception:
                pass

        url = (env_values.get("SUPABASE_URL") or os.environ.get("SUPABASE_URL", "")).rstrip("/")
        key = env_values.get("SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", "")
        bucket = env_values.get("SUPABASE_BUCKET") or os.environ.get("SUPABASE_BUCKET", "student-cards")
        return url, key, bucket

    @staticmethod
    def is_supabase_configured():
        """Return True when real Supabase URL, key, and bucket are set in .env."""
        url, key, bucket = QRManager.load_env()
        if not url or not key or not bucket:
            return False
        if "your-project-id" in url or "your-supabase-key" in key:
            return False
        return url.startswith("http")

    @staticmethod
    def get_supabase_card_url(student_id):
        """Build the public Supabase Storage PNG URL for a student."""
        url, _, bucket = QRManager.load_env()
        safe_id = QRManager._clean_id(student_id)
        return f"{url}/storage/v1/object/public/{bucket}/{safe_id}.png"

    @staticmethod
    def upload_card_to_supabase(student_id, card_png_path):
        """Upload a Student Card PNG to Supabase Storage and return (ok, public_url_or_error)."""
        if not QRManager.is_supabase_configured():
            return False, "Supabase credentials in .env are not configured yet."
        if not card_png_path or not os.path.exists(card_png_path):
            return False, "Card PNG file not found."

        url, key, bucket = QRManager.load_env()
        safe_id = QRManager._clean_id(student_id)
        upload_url = f"{url}/storage/v1/object/{bucket}/{safe_id}.png"
        public_url = QRManager.get_supabase_card_url(student_id)

        headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "image/png",
            "x-upsert": "true",
        }

        try:
            with open(card_png_path, "rb") as f:
                resp = requests.post(upload_url, headers=headers, data=f.read(), timeout=15)
            if resp.status_code in (200, 201):
                return True, public_url
            return False, f"Supabase upload failed ({resp.status_code}): {resp.text}"
        except Exception as error:
            return False, f"Supabase upload error: {error}"

    @staticmethod
    def _build_qr_image(student_record, qr_url=""):
        """Create the plain black-and-white QR code image (Supabase PNG URL or Student ID)."""
        sid = str(student_record.get("student_id", "")).strip()
        qr_text = qr_url.strip() if qr_url and qr_url.strip() else sid

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=4,
        )
        qr.add_data(qr_text)
        qr.make(fit=True)

        qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        return qr_img.resize((260, 260), Image.Resampling.NEAREST)

    @staticmethod
    def generate_qr(student_record, save_path, qr_url=""):
        """Save ONLY the plain QR code PNG image."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        qr_img = QRManager._build_qr_image(student_record, qr_url=qr_url)
        qr_img.save(save_path, format="PNG")
        return save_path

    @staticmethod
    def get_today_attendance_status(student_id):
        """Check attendance.csv for today and return (is_present_today, status_label)."""
        today = datetime.now().strftime("%Y-%m-%d")
        clean_id = str(student_id).strip()
        if os.path.exists(ATTENDANCE_CSV):
            try:
                with open(ATTENDANCE_CSV, "r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        if (
                            row.get("Student ID", "").strip() == clean_id
                            and row.get("Date", "").strip() == today
                            and row.get("Attendance Status", "").strip() == "Present"
                        ):
                            check_time = row.get("Check-in Time", "").strip()
                            return True, f"Attendance Today: YES (Present - {check_time})"
            except Exception:
                pass
        return False, "Attendance Today: NO (Not Marked)"

    @staticmethod
    def save_scanned_card(student_record, photo_path=None, status_text=None):
        """Build and save the full Student Card PNG (with photo + details + YES/NO attendance)."""
        os.makedirs(SCANNED_CARDS_DIR, exist_ok=True)
        sid = str(student_record.get("student_id", ""))
        name = str(student_record.get("name", ""))
        reg_date = str(student_record.get("registered_at", ""))
        samples = str(student_record.get("sample_count", 0))

        if status_text is None:
            _, status_text = QRManager.get_today_attendance_status(sid)

        safe_id = QRManager._clean_id(sid)
        today = datetime.now().strftime("%Y-%m-%d")
        save_path = os.path.join(SCANNED_CARDS_DIR, f"card_{safe_id}_{today}.png")

        qr_url = student_record.get("card_url", "")
        qr_img = QRManager._build_qr_image(student_record, qr_url=qr_url).resize((240, 240), Image.Resampling.NEAREST)

        card = Image.new("RGB", (680, 380), "white")
        draw = ImageDraw.Draw(card)

        header_font = ImageFont.load_default(size=20)
        label_font = ImageFont.load_default(size=18)
        small_font = ImageFont.load_default(size=15)

        draw.rectangle([0, 0, 680, 58], fill=(30, 58, 138))
        draw.text((24, 17), "SMART ATTENDANCE - STUDENT ID CARD", fill="white", font=header_font)
        draw.rectangle([0, 0, 679, 379], outline=(200, 210, 225), width=2)

        card.paste(qr_img, (28, 86))

        if photo_path and os.path.exists(photo_path):
            try:
                face_img = Image.open(photo_path).convert("RGB").resize((115, 115))
                card.paste(face_img, (310, 82))
                draw.rectangle([309, 81, 426, 198], outline=(180, 190, 205), width=2)
            except Exception:
                pass

        info_y = 212
        draw.text((310, info_y), f"Student ID: {sid}", fill=(15, 23, 42), font=label_font)
        draw.text((310, info_y + 30), f"Name: {name}", fill=(15, 23, 42), font=label_font)
        draw.text((310, info_y + 60), f"Samples: {samples}", fill=(71, 85, 105), font=small_font)
        draw.text((310, info_y + 84), f"Registered: {reg_date}", fill=(71, 85, 105), font=small_font)

        if status_text:
            if "YES" in status_text or "Present" in status_text:
                pill_color = (22, 163, 74)
            elif "NO" in status_text or "Not Marked" in status_text:
                pill_color = (217, 119, 6)
            else:
                pill_color = (37, 99, 235)
            draw.rectangle([310, 326, 658, 360], fill=pill_color)
            draw.text((320, 333), status_text, fill="white", font=small_font)

        card.save(save_path, format="PNG")
        return save_path

    @staticmethod
    def sync_student_card(student_record, students_folder=None, status_text=None):
        """Build the Student Card PNG with today's YES/NO status and upload to Supabase if configured."""
        if students_folder is None:
            students_folder = os.path.join(BASE_DIR, "students")

        photo_path = None
        if student_record.get("image_paths"):
            candidate = os.path.join(students_folder, student_record["image_paths"][0])
            if os.path.exists(candidate):
                photo_path = candidate

        card_path = QRManager.save_scanned_card(student_record, photo_path=photo_path, status_text=status_text)
        if QRManager.is_supabase_configured():
            QRManager.upload_card_to_supabase(student_record["student_id"], card_path)
        return card_path

    @staticmethod
    def scan_qr(frame):
        """
        Scan a BGR image/frame for a QR code.
        Supports Supabase .png URLs, ?card= URLs, JSON, Key: Value lines, or plain IDs.
        Returns (record_dict, box_points) or (None, None).
        """
        if frame is None or frame.size == 0:
            return None, None

        try:
            text, points, _ = QRManager.detector.detectAndDecode(frame)
            if not text:
                return None, None

            text = text.strip()

            # 1. URL formats (query parameter OR Supabase .../student_id.png)
            if text.startswith("http://") or text.startswith("https://"):
                parsed_url = urlparse(text)
                params = parse_qs(parsed_url.query)
                found = params.get("id") or params.get("card")
                if found and found[0].strip():
                    return {"student_id": found[0].strip()}, points

                filename = os.path.basename(unquote(parsed_url.path))
                if filename.lower().endswith(".png"):
                    sid_from_file = os.path.splitext(filename)[0].strip()
                    if sid_from_file:
                        return {"student_id": sid_from_file}, points

            # 2. JSON format
            try:
                data = json.loads(text)
                if isinstance(data, dict) and data.get("student_id"):
                    return data, points
            except Exception:
                pass

            # 3. Key: Value text lines
            parsed = {}
            for line in text.splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    k = key.strip().lower()
                    v = val.strip()
                    if k == "student id":
                        parsed["student_id"] = v
                    elif k == "name":
                        parsed["name"] = v
                    elif k == "registered":
                        parsed["registered_at"] = v
                    elif k == "samples":
                        parsed["sample_count"] = v
            if parsed.get("student_id"):
                return parsed, points

            return {"student_id": text}, points
        except Exception:
            return None, None

    @staticmethod
    def draw_qr_box(frame, points, label="QR Scanned"):
        """Draw an outline around the detected QR code in the webcam frame."""
        if points is None:
            return
        pts = np.int32(points).reshape(-1, 2)
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 165, 0), thickness=3)
        x, y = int(pts[0][0]), max(25, int(pts[0][1]) - 10)
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 165, 0), 2)
