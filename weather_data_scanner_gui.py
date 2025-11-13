import pandas as pd
import numpy as np
import argparse
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Parse command line arguments
parser = argparse.ArgumentParser(description="Predict future temperatures based on historical weather data.")
parser.add_argument("csv_file", type=str, help="Path to the input CSV file containing historical weather data.")
parser.add_argument("prediction_date", type=str, help="Date to predict the temperature for (YYYY-MM-DD format).")
args = parser.parse_args()

# Load data from CSV
logging.info(f"Loading data from {args.csv_file}")
df = pd.read_csv(args.csv_file, sep=",", header=0, engine="python")

# Debug: Print first few rows to confirm correct loading
logging.info("First few rows of dataset:")
logging.info(df.head())

# Convert numeric columns
numeric_cols = ["tmin", "tavg", "tmax", "prcp", "wspd", "pres"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert Date to datetime
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")

# Feature engineering: add 'DayOfYear' to capture seasonal patterns
df["DayOfYear"] = df["date"].dt.dayofyear

# Sort by Date
df.sort_values(by="date", inplace=True)

# Create target: shift avg temp by -1 day (predict next day's temp)
df["TargetAvgTemp"] = df["tavg"].shift(-1)

# Impute missing values instead of dropping
for col in ["tmin", "tmax", "prcp", "wspd", "pres", "TargetAvgTemp"]:
    df[col].fillna(df[col].median(), inplace=True)
logging.info(f"Dataset shape after preprocessing: {df.shape}")

# Select features and target
features = ["tmin", "tmax", "prcp", "wspd", "pres", "DayOfYear"]
X = df[features]
y = df["TargetAvgTemp"]

# Train/test split
train_size = int(0.8 * len(df))
if train_size == 0 or len(df) < 2:
    logging.error("Not enough data to split into training and testing sets!")
    raise ValueError("Not enough data to split into training and testing sets!")

X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# Train RandomForestRegressor
if len(X_train) > 0:
    logging.info("Training RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate using RMSE
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5  # Manual square root for older versions
    logging.info(f"Test RMSE: {rmse}")

    # Function to predict any future date
    def predict_future_date(target_date):
        """Predicts the temperature for a given future date."""
        target_date = pd.to_datetime(target_date, format="%Y-%m-%d")
        day_of_year = target_date.timetuple().tm_yday
        
        # Use the last available row's weather stats as a base for future prediction
        day_of_year_series = df.groupby('DayOfYear').mean()
        last_known_data = day_of_year_series.loc[day_of_year, ["tmin", "tmax", "prcp", "wspd", "pres"]].values.reshape(1, -1)
        future_features = pd.DataFrame([np.append(last_known_data, day_of_year)], columns=features)
        
        prediction = model.predict(future_features)[0]
        logging.info(f"Predicted Avg Temp for {target_date.date()}: {prediction:.2f} °F")
        return prediction
    
    # Predict the given date from command line argument
    predict_future_date(args.prediction_date)
else:
    logging.warning("Not enough data to train the model.")

class WeatherForecastGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Weather Forecast Analysis")
        self.root.geometry("1200x800")
        
        # Add window close protocol
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Add a modern theme
        style = ttk.Style()
        style.theme_use('clam')  # or 'alt', 'default', 'classic'
        
        # Configure custom styles
        style.configure('Action.TButton',
                       padding=10,
                       font=('Helvetica', 10, 'bold'))
        style.configure('Title.TLabel',
                       font=('Helvetica', 14, 'bold'),
                       padding=10)
        
        # Add a status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Please load data to begin")
        
        self.df = None
        self.model = None
        self.numeric_cols = ["tmin", "tavg", "tmax", "prcp", "wspd", "pres"]
        self.plot_frame = None
        self.text_display = None
        
        # Add DataFrame display
        self.table_frame = None
        self.tree = None
        
        self.create_gui()
        
        # Load w2.csv by default
        try:
            self.df = pd.read_csv('w2.csv')
            self.preprocess_data()
            self.train_model()
            self.status_var.set("Data loaded successfully!")
        except Exception as e:
            self.status_var.set(f"Failed to load default data: {str(e)}")
            logging.error(f"Failed to load default data: {str(e)}")

    def create_gui(self):
        # Add a title
        title_label = ttk.Label(self.root, 
                               text="Weather Forecast Analysis Dashboard",
                               style='Title.TLabel')
        title_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Create main frames with better styling
        self.control_frame = ttk.LabelFrame(self.root, text="Controls", padding="10")
        self.control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.display_frame = ttk.LabelFrame(self.root, text="Results", padding="10")
        self.display_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Organize buttons in groups
        analysis_frame = ttk.LabelFrame(self.control_frame, text="Analysis Tools", padding="5")
        analysis_frame.pack(side=tk.LEFT, padx=5)
        
        visualization_frame = ttk.LabelFrame(self.control_frame, text="Visualizations", padding="5")
        visualization_frame.pack(side=tk.LEFT, padx=5)
        
        # Add buttons with improved styling
        ttk.Button(analysis_frame, 
                   text="Load Data", 
                   command=self.load_data,
                   style='Action.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(analysis_frame, 
                   text="Basic Statistics",
                   command=self.show_basic_statistics,
                   style='Action.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(analysis_frame,
                   text="Temperature Forecast",
                   command=self.show_forecast_dialog,
                   style='Action.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(analysis_frame,
                  text="View Data Table",
                  command=self.show_data_table,
                  style='Action.TButton').pack(side=tk.LEFT, padx=5)
        
        ttk.Button(visualization_frame,
                   text="Temperature Trends",
                   command=self.show_temperature_trends,
                   style='Action.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(visualization_frame,
                   text="Correlation Analysis",
                   command=self.show_correlation,
                   style='Action.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(visualization_frame,
                   text="Monthly Averages",
                   command=self.show_monthly_averages,
                   style='Action.TButton').pack(side=tk.LEFT, padx=5)
        
        # Add tabs for different display modes
        self.notebook = ttk.Notebook(self.display_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Text display tab
        self.text_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.text_frame, text="Data View")
        
        # Plot display tab
        self.plot_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.plot_frame, text="Plot View")
        
        # Add text display with better styling
        self.text_display = tk.Text(self.text_frame,
                                  height=20,
                                  width=80,
                                  font=('Consolas', 10),
                                  wrap=tk.WORD)
        self.text_display.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.text_frame,
                                orient=tk.VERTICAL,
                                command=self.text_display.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.text_display.configure(yscrollcommand=scrollbar.set)
        
        # Add status bar
        status_bar = ttk.Label(self.root,
                              textvariable=self.status_var,
                              relief=tk.SUNKEN,
                              anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def load_data(self):
        # Update status during loading
        self.status_var.set("Loading data...")
        self.root.update()
        
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            try:
                self.df = pd.read_csv(file_path)
                self.preprocess_data()
                self.train_model()
                self.status_var.set("Data loaded successfully!")
                messagebox.showinfo("Success", "Data loaded and model trained successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load data: {str(e)}")

    def preprocess_data(self):
        # Convert numeric columns
        for col in self.numeric_cols:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")

        # No temperature conversion needed - keep in Fahrenheit
        self.df["date"] = pd.to_datetime(self.df["date"])
        self.df["DayOfYear"] = self.df["date"].dt.dayofyear
        self.df.sort_values(by="date", inplace=True)
        
        self.df["TargetAvgTemp"] = self.df["tavg"].shift(-1)
        for col in ["tmin", "tmax", "prcp", "wspd", "pres", "TargetAvgTemp"]:
            self.df[col].fillna(self.df[col].median(), inplace=True)

    def train_model(self):
        features = ["tmin", "tmax", "prcp", "wspd", "pres", "DayOfYear"]
        X = self.df[features]
        y = self.df["TargetAvgTemp"]
        
        train_size = int(0.8 * len(self.df))
        X_train = X.iloc[:train_size]
        y_train = y.iloc[:train_size]
        
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

    def show_forecast_dialog(self):
        if self.df is None:
            self.status_var.set("Error: No data loaded")
            messagebox.showwarning("Warning", "Please load data first!")
            return
            
        dialog = tk.Toplevel(self.root)
        dialog.title("Temperature Forecast")
        dialog.geometry("400x200")
        
        # Add close protocol for forecast dialog
        dialog.protocol("WM_DELETE_WINDOW", 
                       lambda: self.on_child_closing(dialog))
        
        ttk.Label(dialog, text="Enter prediction date (YYYY-MM-DD):").pack(pady=20)
        date_entry = ttk.Entry(dialog)
        date_entry.pack(pady=10)
        
        def make_prediction():
            try:
                prediction = self.predict_future_date(date_entry.get())
                result = f"Predicted temperature: {prediction:.2f}°F"
                messagebox.showinfo("Forecast Result", result)
            except Exception as e:
                messagebox.showerror("Error", str(e))
            
        ttk.Button(dialog, text="Predict", command=make_prediction).pack(pady=20)

    def predict_future_date(self, target_date):
        target_date = pd.to_datetime(target_date)
        day_of_year = target_date.timetuple().tm_yday
        
        day_of_year_series = self.df.groupby('DayOfYear').mean()
        last_known_data = day_of_year_series.loc[day_of_year, ["tmin", "tmax", "prcp", "wspd", "pres"]].values.reshape(1, -1)
        future_features = pd.DataFrame([np.append(last_known_data, day_of_year)], 
                                     columns=["tmin", "tmax", "prcp", "wspd", "pres", "DayOfYear"])
        
        return self.model.predict(future_features)[0]

    def show_basic_statistics(self):
        if self.df is None:
            messagebox.showwarning("Warning", "Please load data first!")
            return
            
        stats = self.df[self.numeric_cols].describe()
        self.display_results(stats)

    def show_temperature_trends(self):
        if self.df is None:
            messagebox.showwarning("Warning", "Please load data first!")
            return
            
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Yearly trend (already in Fahrenheit)
        yearly_avg = self.df.groupby(self.df['date'].dt.year)['tavg'].mean()
        yearly_avg.plot(ax=ax1, marker='o')
        ax1.set_title('Yearly Temperature Trend')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Average Temperature (°F)')
        
        # Monthly boxplot (already in Fahrenheit)
        sns.boxplot(data=self.df, x=self.df['date'].dt.month, y='tavg', ax=ax2)
        ax2.set_title('Monthly Temperature Distribution')
        ax2.set_xlabel('Month')
        ax2.set_ylabel('Temperature (°F)')
        
        self.display_plot(fig)

    def show_correlation(self):
        if self.df is None:
            messagebox.showwarning("Warning", "Please load data first!")
            return
            
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(self.df[self.numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax)
        ax.set_title('Correlation Matrix')
        self.display_plot(fig)

    def show_monthly_averages(self):
        if self.df is None:
            messagebox.showwarning("Warning", "Please load data first!")
            return
            
        monthly_stats = self.df.groupby(self.df['date'].dt.month)[self.numeric_cols].mean()
        monthly_stats.index = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        self.display_results(monthly_stats)

    def show_data_table(self):
        if self.df is None:
            self.status_var.set("Error: No data loaded")
            messagebox.showwarning("Warning", "Please load data first!")
            return
            
        # Create new window for data table
        data_window = tk.Toplevel(self.root)
        data_window.title("Data View")
        data_window.geometry("1000x600")
        
        # Add close protocol for data window
        data_window.protocol("WM_DELETE_WINDOW", 
                           lambda: self.on_child_closing(data_window))
        
        # Use the DataFrame directly since temperatures are already in Fahrenheit
        display_df = self.df.copy()
        
        # Create frame for table
        self.table_frame = ttk.Frame(data_window)
        self.table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create treeview
        self.tree = ttk.Treeview(self.table_frame)
        self.tree.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)
        
        # Add vertical scrollbar
        vsb = ttk.Scrollbar(self.table_frame, orient="vertical", command=self.tree.yview)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=vsb.set)
        
        # Add horizontal scrollbar
        hsb = ttk.Scrollbar(data_window, orient="horizontal", command=self.tree.xview)
        hsb.pack(fill=tk.X, side=tk.BOTTOM)
        self.tree.configure(xscrollcommand=hsb.set)
        
        # Configure columns
        self.tree["columns"] = list(display_df.columns)
        self.tree["show"] = "headings"
        
        # Set column headings
        for column in display_df.columns:
            self.tree.heading(column, text=column)
            # Set column width based on content
            max_width = max(
                len(str(column)),
                display_df[column].astype(str).str.len().max()
            ) * 10
            self.tree.column(column, width=min(max_width, 200))
        
        # Add data rows
        for idx, row in display_df.iterrows():
            self.tree.insert("", tk.END, values=list(row))
        
        # Add search functionality
        search_frame = ttk.Frame(data_window)
        search_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(search_frame, text="Search:").pack(side=tk.LEFT, padx=5)
        search_var = tk.StringVar()
        search_entry = ttk.Entry(search_frame, textvariable=search_var)
        search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        def search_data(*args):
            search_term = search_var.get().lower()
            self.tree.delete(*self.tree.get_children())
            
            if search_term:
                # Search in all columns
                filtered_df = display_df[
                    display_df.astype(str).apply(
                        lambda x: x.str.lower().str.contains(search_term, na=False)
                    ).any(axis=1)
                ]
                for idx, row in filtered_df.iterrows():
                    self.tree.insert("", tk.END, values=list(row))
            else:
                # Show all data
                for idx, row in display_df.iterrows():
                    self.tree.insert("", tk.END, values=list(row))
        
        search_var.trace('w', search_data)
        
        # Add export button
        export_frame = ttk.Frame(data_window)
        export_frame.pack(fill=tk.X, padx=10, pady=5)
        
        def export_data():
            file_path = filedialog.asksaveasfilename(
                defaultextension='.csv',
                filetypes=[("CSV files", "*.csv")]
            )
            if file_path:
                try:
                    display_df.to_csv(file_path, index=False)
                    messagebox.showinfo("Success", "Data exported successfully!")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to export data: {str(e)}")
        
        ttk.Button(
            export_frame,
            text="Export Data",
            command=export_data,
            style='Action.TButton'
        ).pack(side=tk.RIGHT, padx=5)
        
        self.status_var.set("Displaying data table")

    def display_results(self, data):
        # Show text frame, hide plot frame
        self.plot_frame.pack_forget()
        self.text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.text_display.delete(1.0, tk.END)
        self.text_display.insert(tk.END, str(data))

    def display_plot(self, figure):
        # Hide text frame, show plot frame
        self.text_frame.pack_forget()
        self.plot_frame.pack(fill=tk.BOTH, expand=True)
        
        # Clear previous plot
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
            
        canvas = FigureCanvasTkAgg(figure, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def on_closing(self):
        """Handle window closing event"""
        try:
            # Clean up any resources
            plt.close('all')  # Close all matplotlib figures
            
            # Destroy all child windows
            for widget in self.root.winfo_children():
                if isinstance(widget, tk.Toplevel):
                    widget.destroy()
            
            # Destroy main window
            self.root.destroy()
            
            # Ensure the application exits completely
            self.root.quit()
        except:
            # Force exit if clean shutdown fails
            import sys
            sys.exit(0)

    def on_child_closing(self, window):
        """Handle child window closing event"""
        try:
            # Clean up any resources specific to this window
            plt.close('all')  # Close any matplotlib figures
            window.destroy()
        except:
            # Force close if clean shutdown fails
            window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = WeatherForecastGUI(root)
    root.mainloop()

