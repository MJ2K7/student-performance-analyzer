"""Desktop student performance analyzer."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt

class Analyzer:
    def __init__(self, root):
        self.root = root
        root.title("Student Performance Analyzer")
        root.geometry("1000x650")
        self.data = None
        self.subjects = []
        ttk.Label(root, text="Student Performance Analyzer", font=("Arial", 24, "bold")).pack(pady=18)
        bar = ttk.Frame(root)
        bar.pack(pady=10)
        for label, action in [("Open CSV", self.load), ("Analyze", self.analyze), ("Charts", self.chart), ("Export", self.export)]:
            ttk.Button(bar, text=label, command=action).pack(side="left", padx=8)
        ttk.Label(root, text="Select subject columns below (marks from 0 to 100)").pack()
        self.selection = tk.Listbox(root, selectmode="multiple", height=6, exportselection=False)
        self.selection.pack(fill="x", padx=24)
        self.status = ttk.Label(root, text="Open an anonymized student CSV to begin.")
        self.status.pack(pady=12)
        frame = ttk.Frame(root)
        frame.pack(fill="both", expand=True, padx=24, pady=12)
        self.table = ttk.Treeview(frame, show="headings")
        scroll = ttk.Scrollbar(frame, orient="horizontal", command=self.table.xview)
        scroll.pack(side="bottom", fill="x")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        vertical.pack(side="right", fill="y")
        self.table.configure(xscrollcommand=scroll.set, yscrollcommand=vertical.set)
        self.table.pack(fill="both", expand=True)
        self.results = None

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            data = pd.read_csv(path)
            if data.empty:
                raise ValueError("CSV contains no student records.")
            self.data = data
            self.results = None
            self.selection.delete(0, tk.END)
            for column in data.select_dtypes(include="number").columns:
                self.selection.insert(tk.END, column)
            self.show(data)
            self.status.config(text=f"Loaded {len(data)} records. Select subject columns.")
        except Exception as error:
            messagebox.showerror("Import error", str(error))

    def show(self, data):
        self.table.delete(*self.table.get_children())
        self.table["columns"] = list(data.columns)
        for column in data.columns:
            self.table.heading(column, text=column)
            self.table.column(column, width=130)
        for row in data.itertuples(index=False, name=None):
            self.table.insert("", "end", values=row)

    def analyze(self):
        if self.data is None:
            return
        subjects = [self.selection.get(i) for i in self.selection.curselection()]
        if not subjects:
            messagebox.showwarning("Subjects", "Select at least one subject.")
            return
        marks = self.data[subjects]
        if marks.isna().any().any() or ((marks < 0) | (marks > 100)).any().any():
            messagebox.showerror("Invalid marks", "Marks must be complete and between 0 and 100.")
            return
        self.subjects = subjects
        result = self.data.copy()
        result["Average"] = marks.mean(axis=1).round(2)
        result["Rank"] = result["Average"].rank(ascending=False, method="min").astype(int)
        def grade(mark):
            return next((p for threshold, p in [(90,10),(80,9),(70,8),(60,7),(50,6),(40,5)] if mark >= threshold), 0)
        result["Estimated SGPA"] = marks.apply(lambda col: col.map(grade)).mean(axis=1).round(2)
        result["Result"] = marks.ge(40).all(axis=1).map({True:"Pass", False:"Needs improvement"})
        self.results = result.sort_values("Rank")
        self.show(self.results)
        self.status.config(text=f"Students: {len(result)} | Mean: {result['Average'].mean():.2f}% | SGPA: illustrative, equal credits")

    def chart(self):
        if self.results is None:
            messagebox.showinfo("Charts", "Analyze the dataset first.")
            return
        ax = self.results[self.subjects].mean().plot.bar(title="Subject averages", color="steelblue")
        ax.set_ylabel("Marks")
        ax.set_ylim(0, 100)
        plt.tight_layout()
        plt.show()

    def export(self):
        if self.results is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if path:
            try:
                self.results.to_csv(path, index=False)
                messagebox.showinfo("Export", "Results saved.")
            except Exception as error:
                messagebox.showerror("Export error", str(error))

if __name__ == "__main__":
    root = tk.Tk()
    Analyzer(root)
    root.mainloop()
