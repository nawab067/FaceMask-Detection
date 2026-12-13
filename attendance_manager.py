"""
attendance_manager.py
Saves daily attendance in attendance/attendance.csv and prevents duplicate entries.
"""

import json
import os
import time
from datetime import datetime
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COLUMNS = ["Student ID", "Student Name", "Date", "Check-in Time", "Attendance Status"]
STATUS_PRESENT = "Present"
STATUS_NOT_MARKED = "Not Marked"


class AttendanceManager:
    csv_file = os.path.join(BASE_DIR, "attendance", "attendance.csv")
    unknown_file = os.path.join(BASE_DIR, "attendance", "unknown_events.json")
    last_unknown_time = 0

    @staticmethod
    def _ensure_files():
        # Create attendance/ folder, CSV file, and unknown-log JSON if missing
        os.makedirs(os.path.dirname(AttendanceManager.csv_file), exist_ok=True)
        if not os.path.exists(AttendanceManager.csv_file):
            pd.DataFrame(columns=COLUMNS).to_csv(AttendanceManager.csv_file, index=False)

        os.makedirs(os.path.dirname(AttendanceManager.unknown_file), exist_ok=True)
        if not os.path.exists(AttendanceManager.unknown_file):
            with open(AttendanceManager.unknown_file, "w", encoding="utf-8") as f:
                json.dump({"events": []}, f, indent=2)

    @staticmethod
    def get_records():
        AttendanceManager._ensure_files()
        try:
            df = pd.read_csv(AttendanceManager.csv_file, dtype=str).fillna("")
            for col in COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return df[COLUMNS]
        except Exception:
            return pd.DataFrame(columns=COLUMNS)

    @staticmethod
    def mark_attendance(student_id, student_name):
        # Never mark attendance for unknown persons
        if not student_id or not student_name or student_name == "Unknown Person":
            return {
                "marked": False,
                "already_marked": False,
                "status": STATUS_NOT_MARKED,
                "message": "Unknown Person detected. Attendance not marked.",
            }

        now = datetime.now()
        today = now.strftime("%Y-%m-%d")
        check_in_time = now.strftime("%H:%M:%S")

        df = AttendanceManager.get_records()
        already_present = df[
            (df["Student ID"] == str(student_id))
            & (df["Date"] == today)
            & (df["Attendance Status"] == STATUS_PRESENT)
        ]

        # Stop duplicate attendance on the same day
        if not already_present.empty:
            first_time = already_present.iloc[0]["Check-in Time"]
            return {
                "marked": False,
                "already_marked": True,
                "status": STATUS_PRESENT,
                "message": f"Already marked Present today at {first_time}.",
            }

        new_row = pd.DataFrame([{
            "Student ID": str(student_id),
            "Student Name": str(student_name),
            "Date": today,
            "Check-in Time": check_in_time,
            "Attendance Status": STATUS_PRESENT,
        }])

        updated_df = pd.concat([df, new_row], ignore_index=True)
        updated_df.to_csv(AttendanceManager.csv_file, index=False)

        return {
            "marked": True,
            "already_marked": False,
            "status": STATUS_PRESENT,
            "message": f"Attendance marked Present for {student_name} at {check_in_time}.",
        }

    @staticmethod
    def record_unknown_person(cooldown_seconds=8):
        # Log an unknown visitor once every few seconds (not on every video frame)
        AttendanceManager._ensure_files()
        now_sec = time.time()
        if (now_sec - AttendanceManager.last_unknown_time) < cooldown_seconds:
            return False

        AttendanceManager.last_unknown_time = now_sec
        try:
            with open(AttendanceManager.unknown_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {"events": []}

        now = datetime.now()
        data.setdefault("events", []).append({
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
        })

        with open(AttendanceManager.unknown_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return True

    @staticmethod
    def get_unknown_count(target_date=None):
        AttendanceManager._ensure_files()
        try:
            with open(AttendanceManager.unknown_file, "r", encoding="utf-8") as f:
                events = json.load(f).get("events", [])
        except Exception:
            events = []

        if target_date is None:
            return len(events)
        return sum(1 for ev in events if ev.get("date") == target_date)

    @staticmethod
    def get_daily_summary(students, target_date):
        # Build a table showing both Present and Not Marked students for a date
        df = AttendanceManager.get_records()
        day_df = df[(df["Date"] == target_date) & (df["Attendance Status"] == STATUS_PRESENT)]

        present_times = {row["Student ID"]: row["Check-in Time"] for _, row in day_df.iterrows()}

        rows = []
        for student in students:
            sid = student["student_id"]
            if sid in present_times:
                rows.append({
                    "Student ID": sid,
                    "Student Name": student["name"],
                    "Date": target_date,
                    "Check-in Time": present_times[sid],
                    "Attendance Status": STATUS_PRESENT,
                })
            else:
                rows.append({
                    "Student ID": sid,
                    "Student Name": student["name"],
                    "Date": target_date,
                    "Check-in Time": "-",
                    "Attendance Status": STATUS_NOT_MARKED,
                })

        return pd.DataFrame(rows, columns=COLUMNS)

    @staticmethod
    def filter_records(search_text="", target_date=None, status="All", students=None, show_not_marked=False):
        if show_not_marked and target_date and students is not None:
            df = AttendanceManager.get_daily_summary(students, target_date)
        else:
            df = AttendanceManager.get_records()
            if target_date:
                df = df[df["Date"] == target_date]

        if status != "All":
            df = df[df["Attendance Status"] == status]

        query = search_text.strip().lower()
        if query:
            df = df[
                df["Student ID"].str.lower().str.contains(query, na=False)
                | df["Student Name"].str.lower().str.contains(query, na=False)
            ]

        if not df.empty:
            df = df.sort_values(by=["Date", "Check-in Time"], ascending=[False, False]).reset_index(drop=True)
        return df

    @staticmethod
    def get_stats(total_registered, target_date=None):
        if target_date is None:
            target_date = datetime.now().strftime("%Y-%m-%d")

        df = AttendanceManager.get_records()
        today_present = df[(df["Date"] == target_date) & (df["Attendance Status"] == STATUS_PRESENT)]
        present_count = int(today_present["Student ID"].nunique()) if not today_present.empty else 0
        not_marked_count = max(0, total_registered - present_count)
        percentage = round((present_count / total_registered * 100.0), 1) if total_registered > 0 else 0.0

        recent = df.sort_values(by=["Date", "Check-in Time"], ascending=[False, False]).head(10).reset_index(drop=True)

        return {
            "date": target_date,
            "total_registered": total_registered,
            "total_present": present_count,
            "total_not_marked": not_marked_count,
            "total_unknown": AttendanceManager.get_unknown_count(target_date),
            "attendance_percentage": percentage,
            "recent_records": recent,
            "all_records": df,
        }
