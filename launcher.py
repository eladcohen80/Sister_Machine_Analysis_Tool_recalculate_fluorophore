import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import os
from step1_detection import process_folder_automation, build_output_folder_from_input
from step2_manual_correction import run_correction_gui
from step3_analysis import process_analysis_folder
from step4_summary import process_cycles_summary
import traceback
# הגדרת מראה
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

class CellAnalysisSuite(ctk.CTk): # המחלקה יורשת מהחלון הראשי
    def __init__(self):
        super().__init__() # אתחול החלון הראשי
        self.configure(fg_color="#302E2E")
        self.title("Sister Machine Analysis Tool")
        self.geometry("500x540")

        # --- הגדרת אייקון בחלון (Title Bar) ---
        # פונקציה מובנית של customtkinter להגדרת אייקון עליון
        # שים לב: זה עובד הכי טוב עם קבצי .ico, אך לעיתים גם עם .png
        try:
            icon_path = os.path.join(os.path.dirname(__file__), "sister_machine_logo.ico")
            self.iconbitmap(icon_path)
        except:
            pass # אם הקובץ לא נמצא, התוכנית תמשיך כרגיל

        # --- כותרת ---
        self.title_label = ctk.CTkLabel(self, text="Sister Machine Analysis", text_color="#FFFFFF", font=("Roboto", 24, "bold"))
        self.title_label.pack(pady=40)

        # --- כפתורים ---
        # הגדרות לכפתור "שקוף" עם מסגרת צבעונית
        btn_params = {
            "width": 350,
            "height": 50, 
            "corner_radius": 15,
            "text_color": "#000000" # טקסט שחור כדי שיראו טוב על הרקע הבהיר
        }

        # כפתור אדום בהיר (Salmon/Light Red)
        self.btn1 = ctk.CTkButton(self, text="Step 1 - Cell Detection", 
                                  fg_color="#BD6D6D",border_width=3, border_color= "#F0515E", hover_color="#F0515E",
                                  **btn_params, command=self.run_step1)
        self.btn1.pack(pady=15)

        # כפתור כחול בהיר (Sky Blue)
        self.btn2 = ctk.CTkButton(self, text="Step 2 - Manual Correction", 
                                  fg_color="#6E93C5",border_width=3, border_color="#2d5ecf", hover_color="#2d5ecf",
                                  **btn_params, command=self.run_step2)
        self.btn2.pack(pady=15)

        # כפתור ירוק בהיר (Mint/Light Green)
        self.btn3 = ctk.CTkButton(self, text="Step 3 - Data Analysis", 
                                  fg_color="#8EBB94",border_width=3, border_color="#3eb82b", hover_color="#3eb82b",
                                  **btn_params, command=self.run_step3)
        self.btn3.pack(pady=15)

        # כפתור צהוב - חישובי סיכום על כל קבצי המחזורים
        self.btn4 = ctk.CTkButton(self, text="Step 4 - Summary", 
                      fg_color="#E1E29C", border_width=3, border_color="#EBE727", hover_color="#EBE727",
                      **btn_params, command=self.run_step4)
        self.btn4.pack(pady=15)
        # --- סטטוס ---
        self.status_var = ctk.StringVar(value="Status: Ready")
        self.status_label = ctk.CTkLabel(self, textvariable=self.status_var, text_color="#FFFFFF")
        self.status_label.pack(side="bottom", pady=20)
    
    def set_status(self, message):
        """פונקציה לעדכון טקסט הסטטוס בממשק"""
        if hasattr(self, 'status_var'):
            self.status_var.set(f"Status: {message}")
            self.update_idletasks() # מבטיח שהשינוי יופיע מיד על המסך
    
    
    def disable_buttons(self):
        self.btn1.configure(state="disabled")
        self.btn2.configure(state="disabled")
        self.btn3.configure(state="disabled")
        self.btn4.configure(state="disabled")

    def enable_buttons(self):
        self.btn1.configure(state="normal")
        self.btn2.configure(state="normal")
        self.btn3.configure(state="normal")
        self.btn4.configure(state="normal")

    def run_step1(self):
        input_dir = filedialog.askdirectory(title="Select TIF Input Folder")
        if not input_dir: return
        output_dir = build_output_folder_from_input(input_dir)

        def worker():
            self.btn1.configure(state="disabled")
            def ui_callback(msg):
                self.status_var.set(msg)
                self.update_idletasks()

            try:
                process_folder_automation(input_dir, output_dir, callback=ui_callback)
                messagebox.showinfo("Success", f"Completed!\nOutput: {output_dir}")
            except Exception as e:
                messagebox.showerror("Error", str(e))
                
            finally:
                self.btn1.configure(state="normal")
                self.status_var.set("Status: Ready")

        threading.Thread(target=worker, daemon=True).start()
    # -----------------------------
    # Step 2
    # -----------------------------

    def run_step2(self):

        try:
            self.disable_buttons()
            self.set_status("Running Manual Correction...")

            run_correction_gui()

        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error", str(e))

        finally:
            self.enable_buttons()
            self.set_status("Ready")

    # -----------------------------
    # Step 3
    # -----------------------------

    def run_step3(self):

        analysis_dir = filedialog.askdirectory(
            title="Select Analysis Folder"
        )

        if not analysis_dir:
            return

        def worker():

            try:
                self.disable_buttons()
                self.set_status("Running Data Analysis...")

                process_analysis_folder(
                    analysis_dir
                )

                self.set_status("Finished")

                messagebox.showinfo(
                    "Finished",
                    "Analysis Completed"
                )

            except Exception as e:

                traceback.print_exc()

                messagebox.showerror(
                    "Error",
                    str(e)
                )

            finally:
                self.enable_buttons()
                self.set_status("Ready")

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    # -----------------------------
    # Step 4
    # -----------------------------

    def run_step4(self):

        analysis_dir = filedialog.askdirectory(
            title="Select Folder With _cycles.csv.csv Files"
        )

        if not analysis_dir:
            return

        def worker():

            try:
                self.disable_buttons()
                self.set_status("Running Cycles Summary...")

                output_file = process_cycles_summary(
                    analysis_dir
                )

                self.set_status("Finished")

                messagebox.showinfo(
                    "Finished",
                    f"Cycles summary saved:\n{output_file}"
                )

            except Exception as e:

                traceback.print_exc()

                messagebox.showerror(
                    "Error",
                    str(e)
                )

            finally:
                self.enable_buttons()
                self.set_status("Ready")

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

if __name__ == "__main__":
    import torch

    if torch.cuda.is_available():
        print(f" Success! GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print(" Warning: GPU NOT detected! Running on CPU mode.")
        # אין צורך ב-tk.Tk() כי אנחנו יורשים מ-ctk.CTk במחלקה
    app = CellAnalysisSuite() # בלי לשלוח root
    app.mainloop()