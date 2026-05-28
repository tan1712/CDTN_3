import os
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score, GridSearchCV, KFold
import joblib
import warnings
import logging
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.ERROR, filename='error_log.txt', 
                   format='%(asctime)s - %(levelname)s - %(message)s')

# Cau hinh matplotlib
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

class StudentScoreAnalyzer:
    def __init__(self, file_path='student_scores_viet_university.xlsx'):
        self.file_path = file_path
        self.df = None
        self.df_clean = None
        self.target_col = None
        self.numeric_cols = []
        self.missing_data = None
        self.missing_after_clean = None
        self.rows_dropped_missing = 0
        self.columns_dropped_all_null = []
        self.duplicate_info = None
        self.summary_stats = None
        self.overall_stats = None
        self.col_stats = None
        self.correlation = None
        self.strong_corr = None
        self.outliers = None
        self.model_results = None

    def run(self):
        self.load_data()
        self.clean_data()
        self.compute_statistics()
        self.compute_correlation()
        self.detect_outliers()
        self.train_models()

    def load_data(self):
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File du lieu khong tim thay: {self.file_path}")
        # Support Excel and CSV
        if self.file_path.lower().endswith('.csv'):
            self.df = pd.read_csv(self.file_path)
        else:
            self.df = pd.read_excel(self.file_path)
        self.df_raw = self.df.copy()
        self.missing_data = self.df.isnull().sum()

    def clean_data(self):
        self.missing_data = self.df.isnull().sum()
        # Convert any numeric-like columns to numeric to avoid mis-display after cleaning
        for col in self.df.columns:
            if self.df[col].dtype == object:
                coerced = pd.to_numeric(self.df[col], errors='ignore')
                if coerced.dtype != object:
                    self.df[col] = coerced

        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        # If there are still no numeric columns, attempt a broader coercion pass
        if len(self.numeric_cols) == 0:
            for col in self.df.columns:
                try:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                except Exception:
                    pass
            self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        # Fill missing values for numeric columns with mean
        for col in self.numeric_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col] = self.df[col].fillna(self.df[col].mean())

        # Fill missing values for non-numeric columns with mode or placeholder
        non_numeric_cols = self.df.select_dtypes(exclude=[np.number]).columns.tolist()
        for col in non_numeric_cols:
            if self.df[col].isnull().sum() > 0:
                try:
                    mode = self.df[col].mode(dropna=True)
                    if len(mode) > 0:
                        self.df[col] = self.df[col].fillna(mode[0])
                    else:
                        self.df[col] = self.df[col].fillna('Unknown')
                except Exception:
                    self.df[col] = self.df[col].fillna('Unknown')

        # Drop any fully empty columns that cannot be imputed reliably
        self.columns_dropped_all_null = [col for col in self.df.columns if self.df[col].isnull().all()]
        if self.columns_dropped_all_null:
            self.df.drop(columns=self.columns_dropped_all_null, inplace=True)

        # Recompute numeric columns after dropping any all-null columns
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        # Do not drop rows for missing values; handle missing values cell by cell.
        self.rows_dropped_missing = 0

        before = len(self.df)
        self.df_clean = self.df.drop_duplicates().reset_index(drop=True)
        after = len(self.df_clean)
        self.duplicate_info = {'before': before, 'after': after, 'removed': before - after}
        self.missing_after_clean = self.df_clean.isnull().sum()

        # Ensure target column exists
        if self.target_col is None and len(self.numeric_cols) > 0:
            self.target_col = self.numeric_cols[0]

    def compute_statistics(self):
        self.summary_stats = self.df_clean[self.numeric_cols].describe()
        self.overall_stats = {
            'max': float(self.df_clean[self.numeric_cols].max().max()),
            'min': float(self.df_clean[self.numeric_cols].min().min()),
            'mean': float(self.df_clean[self.numeric_cols].mean().mean()),
            'std': float(self.df_clean[self.numeric_cols].std().mean())
        }
        self.col_stats = {}
        for col in self.numeric_cols:
            self.col_stats[col] = {
                'mean': float(self.df_clean[col].mean()),
                'median': float(self.df_clean[col].median()),
                'std': float(self.df_clean[col].std()),
                'q1': float(self.df_clean[col].quantile(0.25)),
                'q3': float(self.df_clean[col].quantile(0.75)),
                'min': float(self.df_clean[col].min()),
                'max': float(self.df_clean[col].max())
            }

    def compute_correlation(self):
        self.correlation = self.df_clean[self.numeric_cols].corr()
        self.strong_corr = []
        for i in range(len(self.correlation.columns)):
            for j in range(i + 1, len(self.correlation.columns)):
                value = float(self.correlation.iloc[i, j])
                if abs(value) > 0.5:
                    self.strong_corr.append({
                        'col1': self.correlation.columns[i],
                        'col2': self.correlation.columns[j],
                        'value': value
                    })

    def detect_outliers(self):
        self.outliers = {}
        for col in self.numeric_cols:
            Q1 = self.df_clean[col].quantile(0.25)
            Q3 = self.df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            rows = self.df_clean[(self.df_clean[col] < lower) | (self.df_clean[col] > upper)]
            self.outliers[col] = {'count': len(rows), 'rows': rows}

    def train_models(self):
        if self.target_col is None or self.target_col not in self.numeric_cols:
            self.model_results = None
            return
        features = [c for c in self.numeric_cols if c != self.target_col]
        if len(features) < 1:
            self.model_results = None
            return

        X = self.df_clean[features]
        y = self.df_clean[self.target_col]

        # Simple train/test split for plot & final metrics
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Linear Regression with CV
        lr = LinearRegression()
        lr_cv_scores = cross_val_score(lr, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='r2')
        lr.fit(X_train, y_train)
        y_pred_lr = lr.predict(X_test)
        lr_mse = mean_squared_error(y_test, y_pred_lr)
        lr_rmse = np.sqrt(lr_mse)
        lr_mae = mean_absolute_error(y_test, y_pred_lr)
        lr_r2 = r2_score(y_test, y_pred_lr)

        # Random Forest with GridSearchCV
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        param_grid = {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]}
        grid = GridSearchCV(rf, param_grid, cv=3, scoring='r2')
        grid.fit(X_train, y_train)
        rf_best = grid.best_estimator_
        y_pred_rf = rf_best.predict(X_test)
        rf_mse = mean_squared_error(y_test, y_pred_rf)
        rf_rmse = np.sqrt(rf_mse)
        rf_mae = mean_absolute_error(y_test, y_pred_rf)
        rf_r2 = r2_score(y_test, y_pred_rf)

        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': rf_best.feature_importances_
        }).sort_values('Importance', ascending=False)

        # Cross-val scores summary
        rf_cv_scores = cross_val_score(rf_best, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='r2')

        # Save best model
        best_model = rf_best if rf_r2 > lr_r2 else lr
        try:
            joblib.dump(best_model, 'best_model.joblib')
        except Exception:
            pass

        self.model_results = {
            'X_test': X_test,
            'y_test': y_test,
            'y_pred_lr': y_pred_lr,
            'y_pred_rf': y_pred_rf,
            'lr': {'mse': lr_mse, 'rmse': lr_rmse, 'mae': lr_mae, 'r2': lr_r2, 'cv_r2_mean': float(np.mean(lr_cv_scores))},
            'rf': {'mse': rf_mse, 'rmse': rf_rmse, 'mae': rf_mae, 'r2': rf_r2, 'cv_r2_mean': float(np.mean(rf_cv_scores))},
            'best': 'Random Forest' if rf_r2 > lr_r2 else 'Linear Regression',
            'feature_importance': feature_importance
        }

    def _format_float_for_display(self, x):
        if pd.isna(x):
            return ''
        text = f"{x:.2f}"
        # remove trailing zeros and unnecessary decimal point
        if '.' in text:
            text = text.rstrip('0').rstrip('.')
        return text

    def get_data_sample_text(self, n=10):
        sample = self.df_clean.head(n)
        return sample.to_string(index=False, float_format=self._format_float_for_display)

    def get_full_data_text(self):
        return self.df_clean.to_string(index=False, float_format=self._format_float_for_display)

    def get_summary_text(self):
        lines = [
            f"So dong: {len(self.df_clean)}",
            f"So cot: {len(self.df_clean.columns)}",
            "",
            "Cot numeric:",
            ", ".join(self.numeric_cols),
            "",
            "Missing values (truoc xu ly):",
            self.missing_data[self.missing_data > 0].to_string() if self.missing_data.sum() > 0 else 'Khong co missing values',
            "",
            "Missing values (sau lam sach):",
            self.missing_after_clean[self.missing_after_clean > 0].to_string() if self.missing_after_clean is not None and self.missing_after_clean.sum() > 0 else 'Khong con missing values',
            "",
            "Xu ly missing tren tung o; khong loai dong do missing values.",
            f"",
            f"Da loai bo cot toan null: {', '.join(self.columns_dropped_all_null)}" if self.columns_dropped_all_null else 'Khong loai cot toan null.',
            "",
            "Duplicate rows:",
            f"Truoc khi xoa: {self.duplicate_info['before']}",
            f"Sau khi xoa: {self.duplicate_info['after']}",
            f"Da xoa: {self.duplicate_info['removed']}"
        ]
        return '\n'.join(lines)

    def get_statistics_text(self):
        lines = [
            f"Diem cao nhat: {self.overall_stats['max']:.2f}",
            f"Diem thap nhat: {self.overall_stats['min']:.2f}",
            f"Diem trung binh: {self.overall_stats['mean']:.2f}",
            f"Do lech chuan: {self.overall_stats['std']:.2f}",
            "",
            "Chi tiet tung cot:",
        ]
        for col, stats in self.col_stats.items():
            lines.append(f"{col}:")
            lines.append(f"  - Trung binh: {stats['mean']:.2f}")
            lines.append(f"  - Median: {stats['median']:.2f}")
            lines.append(f"  - Do lech chuan: {stats['std']:.2f}")
            lines.append(f"  - 25%: {stats['q1']:.2f}")
            lines.append(f"  - 75%: {stats['q3']:.2f}")
            lines.append(f"  - Pham vi: [{stats['min']:.2f}, {stats['max']:.2f}]\n")
        return '\n'.join(lines)

    def get_correlation_text(self):
        lines = ["Ma tran tuong quan:", self.correlation.to_string(), "", "Tuong quan manh:"]
        if self.strong_corr:
            for item in self.strong_corr:
                lines.append(f"- {item['col1']} <-> {item['col2']}: {item['value']:.3f}")
        else:
            lines.append('Khong co tuong quan manh')
        return '\n'.join(lines)

    def get_outliers_text(self):
        lines = ["Outliers phat hien:"]
        for col, data in self.outliers.items():
            lines.append(f"- {col}: {data['count']} outlier(s)")
        return '\n'.join(lines)

    def get_model_text(self):
        if self.model_results is None:
            return 'Khong co du lieu de xay dung mo hinh.'
        lr = self.model_results['lr']
        rf = self.model_results['rf']
        lines = [
            "Ket qua mo hinh:",
            "Linear Regression:",
            f"  - RMSE: {lr['rmse']:.4f}",
            f"  - MAE: {lr['mae']:.4f}",
            f"  - R²: {lr['r2']:.4f}",
            "",
            "Random Forest:",
            f"  - RMSE: {rf['rmse']:.4f}",
            f"  - MAE: {rf['mae']:.4f}",
            f"  - R²: {rf['r2']:.4f}",
            "",
            f"Mo hinh tot nhat: {self.model_results['best']}"
        ]
        return '\n'.join(lines)

    def get_insights_text(self):
        lines = [
            "Summary:",
            f"- Tong so sinh vien: {len(self.df_clean)}",
            f"- Diem trung binh toan bo cac cot: {self.overall_stats['mean']:.2f}",
            f"- Do lech chuan trung binh: {self.overall_stats['std']:.2f}",
            "",
            "Insights:",
        ]
        if self.numeric_cols:
            means = sorted(self.col_stats.items(), key=lambda x: x[1]['mean'], reverse=True)
            highest = means[0][0]
            lowest = means[-1][0]
            lines.append(f"- Cot co diem trung binh cao nhat la {highest} ({self.col_stats[highest]['mean']:.2f}).")
            lines.append(f"- Cot co diem trung binh thap nhat la {lowest} ({self.col_stats[lowest]['mean']:.2f}).")
            if self.outliers:
                outlier_cols = [col for col, data in self.outliers.items() if data['count'] > 0]
                if outlier_cols:
                    lines.append(f"- Phat hien outlier tren: {', '.join(outlier_cols)}.")
                else:
                    lines.append("- Khong phat hien outlier trong cac cot cham diem so.")
        else:
            lines.append("- Khong co cot numeric de phan tich chi tiet.")

        if self.strong_corr:
            lines.append("- Co cac tuong quan manh giua mot so bien:")
            for item in self.strong_corr:
                lines.append(f"  + {item['col1']} va {item['col2']}: {item['value']:.3f}")
        else:
            lines.append("- Khong co tuong quan manh giua cac cot numeric (|r| > 0.5).")

        if self.model_results is not None:
            best = self.model_results['best']
            lr_cv = self.model_results['lr'].get('cv_r2_mean', None)
            rf_cv = self.model_results['rf'].get('cv_r2_mean', None)
            lines.append(f"- Mô hình tốt nhất hiện tại: {best}.")
            if lr_cv is not None and rf_cv is not None:
                lines.append(f"- R² trung bình CV: Linear Regression = {lr_cv:.3f}, Random Forest = {rf_cv:.3f}.")
            lines.append(f"- R² trên tập kiểm tra: Linear Regression = {self.model_results['lr']['r2']:.3f}, Random Forest = {self.model_results['rf']['r2']:.3f}.")
            if self.model_results['rf']['r2'] < 0.5 and self.model_results['lr']['r2'] < 0.5:
                lines.append("- Dữ liệu hiện tại khó dự đoán tốt bằng mô hình hồi quy, cần thêm đặc trưng hoặc tăng kích thước dữ liệu.")
        else:
            lines.append("- Chua co du lieu de xay dung mo hinh do thieu cot numeric hoac du lieu.")

        lines.append("")
        lines.append("De xuat:")
        lines.append("1. Tập trung hỗ trợ những sinh viên có điểm trung bình thấp nhất trong các môn có điểm trung bình thấp.")
        lines.append("2. Tăng cường ôn luyện cho các môn có tương quan mạnh với điểm tổng thể.")
        lines.append("3. Kiểm tra thêm nguyên nhân outlier nếu có học viên điểm quá thấp hoặc quá cao.")
        lines.append("4. Nếu mô hình chưa đạt, thêm kỹ năng/biến phụ trợ như số giờ học, số lần vắng mặt, hoặc phân loại PASS/FAIL.")
        return '\n'.join(lines)

    def create_histogram_figure(self):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Phan Phoi Diem Sinh Vien', fontsize=16, fontweight='bold')
        for idx, col in enumerate(self.numeric_cols[:4]):
            ax = axes[idx // 2, idx % 2]
            ax.hist(self.df_clean[col], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
            ax.set_xlabel('Diem', fontweight='bold')
            ax.set_ylabel('So luong sinh vien', fontweight='bold')
            ax.set_title(f'Phan Phoi Diem {col}', fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.axvline(self.df_clean[col].mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Trung binh: {self.df_clean[col].mean():.2f}')
            ax.legend()
        plt.tight_layout()
        return fig

    def create_correlation_figure(self):
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(self.correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                    square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title('Ma Tran Tuong Quan Giua Cac Diem', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    def create_boxplot_figure(self):
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Define colors for each box
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightsalmon', 'lightcyan', 'lightpink', 'lightyellow']
        bp = self.df_clean[self.numeric_cols].boxplot(ax=ax, patch_artist=True, return_type='dict')
        
        # Color each box differently
        for patch, color in zip(bp['boxes'], colors[:len(self.numeric_cols)]):
            patch.set_facecolor(color)
            patch.set_edgecolor('darkblue')
            patch.set_linewidth(1.5)
        
        # Style median lines
        for median in bp['medians']:
            median.set_color('red')
            median.set_linewidth(2)
        
        # Style whiskers and caps
        for whisker in bp['whiskers']:
            whisker.set_color('darkblue')
            whisker.set_linewidth(1.5)
        
        for cap in bp['caps']:
            cap.set_color('darkblue')
            cap.set_linewidth(1.5)
        
        # Style fliers (outliers)
        for flier in bp['fliers']:
            flier.set(marker='o', markerfacecolor='red', markersize=6, alpha=0.6)
        
        ax.set_title('Biểu đồ Boxplot - Phát hiện điểm bất thường', fontsize=14, fontweight='bold')
        ax.set_ylabel('Điểm', fontweight='bold')
        ax.set_xlabel('Loại điểm', fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def create_scatter_figure(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        col1, col2 = self.numeric_cols[0], self.numeric_cols[1]
        ax.scatter(self.df_clean[col1], self.df_clean[col2], alpha=0.6, s=50)
        ax.set_xlabel(col1, fontweight='bold')
        ax.set_ylabel(col2, fontweight='bold')
        ax.set_title(f'Tuong Quan: {col1} vs {col2}', fontsize=14, fontweight='bold')
        z = np.polyfit(self.df_clean[col1], self.df_clean[col2], 1)
        p = np.poly1d(z)
        ax.plot(self.df_clean[col1], p(self.df_clean[col1]), 'r--', linewidth=2, label='Duong xu the')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def create_summary_bar_figure(self):
        fig, ax = plt.subplots(figsize=(12, 6))
        stats = self.df_clean[self.numeric_cols].describe().loc[['mean', 'std', 'min', 'max']].T
        stats.plot(kind='bar', ax=ax, width=0.8)
        ax.set_title('Thong Ke Mo Ta Cac Cot Diem', fontsize=14, fontweight='bold')
        ax.set_ylabel('Gia Tri', fontweight='bold')
        ax.set_xlabel('Loai Diem', fontweight='bold')
        ax.legend(title='Thong Ke', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        return fig

    def create_prediction_figure(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        y_test = self.model_results['y_test']
        lr_r2 = self.model_results['lr']['r2']
        rf_r2 = self.model_results['rf']['r2']
        axes[0].scatter(y_test, self.model_results['y_pred_lr'], alpha=0.6, s=50)
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('Gia tri thuc te')
        axes[0].set_ylabel('Gia tri du bao')
        axes[0].set_title(f'Linear Regression (R² = {lr_r2:.4f})')
        axes[0].grid(True, alpha=0.3)

        axes[1].scatter(y_test, self.model_results['y_pred_rf'], alpha=0.6, s=50, color='orange')
        axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[1].set_xlabel('Gia tri thuc te')
        axes[1].set_ylabel('Gia tri du bao')
        axes[1].set_title(f'Random Forest (R² = {rf_r2:.4f})')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    def create_feature_importance_figure(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        feature_importance = self.model_results['feature_importance']
        ax.barh(feature_importance['Feature'], feature_importance['Importance'], color='skyblue')
        ax.set_title('Do Quan Trong Cac Bien Dac Trung (Random Forest)', fontweight='bold')
        ax.set_xlabel('Do quan trong', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        return fig

    def export_report(self, path):
        # Export summary, stats, correlation, outliers and model metrics to an Excel file
        try:
            base_dir = os.path.dirname(path)
            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                # Summary
                summary_text = self.get_summary_text()
                pd.DataFrame({'Summary': summary_text.splitlines()}).to_excel(writer, sheet_name='Summary', index=False)

                # Statistics
                try:
                    self.summary_stats.to_excel(writer, sheet_name='Descriptive')
                except Exception:
                    pd.DataFrame(self.col_stats).to_excel(writer, sheet_name='Descriptive')

                # Correlation
                try:
                    self.correlation.to_excel(writer, sheet_name='Correlation')
                except Exception:
                    pd.DataFrame().to_excel(writer, sheet_name='Correlation')

                # Outliers counts
                out_df = pd.DataFrame([{'column': k, 'outliers_count': v['count']} for k, v in self.outliers.items()])
                out_df.to_excel(writer, sheet_name='Outliers', index=False)

                # Model metrics
                if self.model_results is not None:
                    model_metrics = {
                        'metric': ['lr_rmse', 'lr_mae', 'lr_r2', 'lr_cv_r2', 'rf_rmse', 'rf_mae', 'rf_r2', 'rf_cv_r2', 'best_model'],
                        'value': [
                            self.model_results['lr']['rmse'],
                            self.model_results['lr']['mae'],
                            self.model_results['lr']['r2'],
                            self.model_results['lr'].get('cv_r2_mean', ''),
                            self.model_results['rf']['rmse'],
                            self.model_results['rf']['mae'],
                            self.model_results['rf']['r2'],
                            self.model_results['rf'].get('cv_r2_mean', ''),
                            self.model_results['best']
                        ]
                    }
                    pd.DataFrame(model_metrics).to_excel(writer, sheet_name='Model_Metrics', index=False)

            # Save figures
            try:
                figs = {
                    'histogram.png': self.create_histogram_figure(),
                    'correlation.png': self.create_correlation_figure(),
                    'boxplot.png': self.create_boxplot_figure(),
                }
                for fname, fig in figs.items():
                    fpath = os.path.join(base_dir, fname)
                    fig.savefig(fpath, bbox_inches='tight')
                    plt.close(fig)
            except Exception:
                pass
        except Exception as e:
            raise

class ScoreApp:
    def __init__(self, root):
        self.root = root
        self.analyzer = StudentScoreAnalyzer()
        self.target_selector = None
        self.canvas = None
        self.plot_frame = None
        self.chart_selector = None
        self.summary_text_widget = None
        self.data_text_widget = None
        self.eda_text_widget = None
        self.insights_text_widget = None
        self.file_entry = None
        self.status_label = None
        self.model_summary_label = None
        self.best_model_label = None
        self.lr_metrics_labels = {}
        self.rf_metrics_labels = {}
        self.plot_functions = {
            'Phân phối điểm': self.analyzer.create_histogram_figure,
            'Tương quan': self.analyzer.create_correlation_figure,
            'Boxplot điểm': self.analyzer.create_boxplot_figure,
            'Scatter: điểm 1 vs điểm 2': self.analyzer.create_scatter_figure,
            'Thống kê mô tả': self.analyzer.create_summary_bar_figure,
            'Dự báo mô hình': self.analyzer.create_prediction_figure,
            'Độ quan trọng biến': self.analyzer.create_feature_importance_figure
        }
        self.build_ui()

    def build_ui(self):
        self.root.title('Phan tich diem sinh vien')
        self.root.geometry('1200x780')

        control_frame = ttk.Frame(self.root)
        control_frame.pack(fill='x', padx=10, pady=8)

        ttk.Label(control_frame, text='File du lieu:', font=('Arial', 11, 'bold')).pack(side='left')
        self.file_entry = ttk.Entry(control_frame, width=50)
        self.file_entry.pack(side='left', padx=8)
        self.target_selector = ttk.Combobox(control_frame, values=[], state='readonly', width=18)
        self.target_selector.pack(side='left', padx=(0, 4))
        ttk.Button(control_frame, text='Set target', command=self.set_target_from_ui).pack(side='left', padx=4)
        ttk.Button(control_frame, text='Chon file', command=self.browse_file).pack(side='left', padx=4)
        ttk.Button(control_frame, text='Phan tich', command=self.analyze_file).pack(side='left', padx=4)
        ttk.Button(control_frame, text='Export báo cáo', command=self.export_report).pack(side='left', padx=4)
        self.status_label = ttk.Label(control_frame, text='Chua co file duoc chon.', foreground='blue')
        self.status_label.pack(side='left', padx=12)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill='both', expand=True)

        summary_tab = ttk.Frame(notebook)
        data_tab = ttk.Frame(notebook)
        eda_tab = ttk.Frame(notebook)
        charts_tab = ttk.Frame(notebook)
        model_tab = ttk.Frame(notebook)
        insights_tab = ttk.Frame(notebook)

        notebook.add(summary_tab, text='Tong Quan')
        notebook.add(data_tab, text='Du Lieu')
        notebook.add(eda_tab, text='EDA')
        notebook.add(charts_tab, text='Bieu Do')
        notebook.add(model_tab, text='Mo Hinh')
        notebook.add(insights_tab, text='Nhan Xet')

        self.create_summary_tab(summary_tab)
        self.create_data_tab(data_tab)
        self.create_eda_tab(eda_tab)
        self.create_charts_tab(charts_tab)
        self.create_model_tab(model_tab)
        self.create_insights_tab(insights_tab)

    def browse_file(self):
        filename = filedialog.askopenfilename(
            title='Chon file Excel',
            filetypes=[('Excel files', '*.xlsx *.xls'), ('CSV files', '*.csv'), ('All files', '*.*')]
        )
        if filename:
            self.file_entry.delete(0, tk.END)
            self.file_entry.insert(0, filename)
            self.status_label.config(text='File duoc chon: ' + os.path.basename(filename), foreground='green')
            # Pre-fill target selector choices when file chosen
            try:
                self.analyzer.file_path = filename
                self.analyzer.load_data()
                self.analyzer.clean_data()
                numeric = self.analyzer.numeric_cols
                if numeric:
                    self.target_selector['values'] = numeric
                    self.target_selector.set(numeric[0])
            except Exception:
                pass

    def analyze_file(self):
        filepath = self.file_entry.get().strip()
        if not filepath:
            messagebox.showwarning('Chưa chọn file', 'Vui lòng chọn một file Excel để phân tích.')
            return
        
        if not os.path.exists(filepath):
            messagebox.showerror('File không tồn tại', f'File không tìm thấy: {filepath}')
            return
        
        if not filepath.lower().endswith(('.xlsx', '.xls', '.csv')):
            messagebox.showerror('File không hợp lệ', 'Vui lòng chọn file Excel hoặc CSV (.xlsx, .xls, .csv)')
            return
        
        try:
            self.analyzer.file_path = filepath
            # load & run full pipeline
            self.analyzer.run()
            # if UI target selector exists, set to analyzer.target_col
            if self.target_selector and self.analyzer.target_col:
                try:
                    self.target_selector.set(self.analyzer.target_col)
                except Exception:
                    pass
            self.status_label.config(text='Phân tích hoàn tất: ' + os.path.basename(filepath), foreground='green')
            self.update_tabs()
            self.display_plot('Phân phối điểm')
        except Exception as e:
            logging.error(f'Error in analyze_file: {e}', exc_info=True)
            messagebox.showerror('Lỗi', f'Không thể phân tích file: {e}')
            self.status_label.config(text='Lỗi khi phân tích file.', foreground='red')

    def create_summary_tab(self, frame):
        self.summary_text_widget = scrolledtext.ScrolledText(frame, wrap=tk.WORD, font=('Consolas', 11))
        self.summary_text_widget.pack(fill='both', expand=True, padx=10, pady=10)
        self.summary_text_widget.insert('1.0', 'Chua co du lieu. Vui long chon file va bam Phan tich.')
        self.summary_text_widget.config(state='disabled')

    def create_data_tab(self, frame):
        self.data_text_widget = scrolledtext.ScrolledText(frame, wrap=tk.WORD, font=('Consolas', 10))
        self.data_text_widget.pack(fill='both', expand=True, padx=10, pady=10)
        self.data_text_widget.insert('1.0', 'Chua co du lieu. Bam Phan tich de doc file.')
        self.data_text_widget.config(state='disabled')

    def create_eda_tab(self, frame):
        self.eda_text_widget = scrolledtext.ScrolledText(frame, wrap=tk.WORD, font=('Consolas', 11))
        self.eda_text_widget.pack(fill='both', expand=True, padx=10, pady=10)
        self.eda_text_widget.insert('1.0', 'Chua co du lieu EDA. Bam Phan tich de xem thong ke.')
        self.eda_text_widget.config(state='disabled')

    def create_charts_tab(self, frame):
        left = ttk.Frame(frame)
        left.pack(side='left', fill='y', padx=10, pady=10)
        right = ttk.Frame(frame)
        right.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        ttk.Label(left, text='Chọn biểu đồ:', font=('Arial', 12, 'bold')).pack(pady=(0, 10))
        self.chart_selector = ttk.Combobox(left, values=list(self.plot_functions.keys()), state='readonly', width=26)
        self.chart_selector.set('Chọn biểu đồ ...')
        self.chart_selector.pack(pady=(0, 10))
        ttk.Button(left, text='Hiển thị biểu đồ', command=self.display_selected_chart).pack(fill='x', pady=4)

        ttk.Label(left, text='Gợi ý: chọn biểu đồ để xem thêm thông tin', wraplength=200).pack(pady=(20, 4))
        ttk.Label(left, text='- Phân phối điểm: xem phân phối từng môn\n- Tương quan: ma trận tương quan\n- Boxplot điểm: phát hiện điểm bất thường\n- Scatter: xem quan hệ hai biến', justify='left', wraplength=200).pack()

        self.plot_frame = right
        self.plot_placeholder = ttk.Label(right, text='Chưa có biểu đồ. Bấm Phân tích hoặc chọn biểu đồ.', font=('Arial', 12), foreground='gray')
        self.plot_placeholder.pack(fill='both', expand=True, padx=10, pady=10)

    def create_model_tab(self, frame):
        left = ttk.Frame(frame)
        left.pack(side='left', fill='y', padx=10, pady=10)
        right = ttk.Frame(frame)
        right.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        ttk.Label(left, text='Kết quả mô hình', font=('Arial', 12, 'bold')).pack(pady=(0, 10))
        self.model_summary_label = ttk.Label(left, text='Chưa có dữ liệu mô hình. Bấm Phân tích để tạo mô hình.', wraplength=320, justify='left')
        self.model_summary_label.pack(fill='x', pady=(0, 10))

        lr_frame = ttk.LabelFrame(left, text='Linear Regression', padding=10)
        lr_frame.pack(fill='x', pady=5)
        for key in ['RMSE', 'MAE', 'R²']:
            label = ttk.Label(lr_frame, text=f'{key}: -')
            label.pack(anchor='w', pady=2)
            self.lr_metrics_labels[key] = label

        rf_frame = ttk.LabelFrame(left, text='Random Forest', padding=10)
        rf_frame.pack(fill='x', pady=5)
        for key in ['RMSE', 'MAE', 'R²']:
            label = ttk.Label(rf_frame, text=f'{key}: -')
            label.pack(anchor='w', pady=2)
            self.rf_metrics_labels[key] = label

        self.best_model_label = ttk.Label(left, text='Mô hình phù hợp: ?', font=('Arial', 11, 'bold'))
        self.best_model_label.pack(fill='x', pady=(10, 5))

        ttk.Label(right, text='Biểu đồ mô hình', font=('Arial', 12, 'bold')).pack(pady=(0, 10))
        chart_area = ttk.Frame(right)
        chart_area.pack(fill='both', expand=True)
        self.plot_frame_model = chart_area

        button_frame = ttk.Frame(left)
        button_frame.pack(fill='x', pady=10)
        ttk.Button(button_frame, text='Hiển thị dự báo', command=lambda: self.display_plot('Dự báo mô hình')).pack(side='left', padx=5)
        ttk.Button(button_frame, text='Độ quan trọng biến', command=lambda: self.display_plot('Độ quan trọng biến')).pack(side='left', padx=5)

    def create_insights_tab(self, frame):
        self.insights_text_widget = scrolledtext.ScrolledText(frame, wrap=tk.WORD, font=('Consolas', 11))
        self.insights_text_widget.pack(fill='both', expand=True, padx=10, pady=10)
        self.insights_text_widget.insert('1.0', 'Chua co thong tin. Bam Phan tich de xem nhan xet va de xuat.')
        self.insights_text_widget.config(state='disabled')

    def update_tabs(self):
        self.update_text_widget(self.summary_text_widget, self.get_summary_tab_text())
        self.update_text_widget(self.data_text_widget, self.analyzer.get_full_data_text())
        self.update_text_widget(self.eda_text_widget, self.get_eda_tab_text())
        self.update_model_metrics()
        self.update_text_widget(self.insights_text_widget, self.analyzer.get_insights_text())
        if hasattr(self, 'plot_placeholder') and self.plot_placeholder:
            self.plot_placeholder.destroy()
            self.plot_placeholder = None

    def update_text_widget(self, widget, text):
        widget.config(state='normal')
        widget.delete('1.0', tk.END)
        widget.insert('1.0', text)
        widget.config(state='disabled')

    def display_selected_chart(self):
        if not self.chart_selector:
            return
        chart_name = self.chart_selector.get()
        if chart_name not in self.plot_functions:
            messagebox.showwarning('Chưa chọn biểu đồ', 'Vui lòng chọn biểu đồ để hiển thị.')
            return
        self.display_plot(chart_name)

    def update_model_metrics(self):
        try:
            if self.analyzer.model_results is None:
                self.model_summary_label.config(text='Chưa có dữ liệu mô hình. Bấm Phân tích để tạo mô hình.')
                self.best_model_label.config(text='Mô hình phù hợp: ?')
                for label in self.lr_metrics_labels.values():
                    label.config(text=label.cget('text').split(':')[0] + ': -')
                for label in self.rf_metrics_labels.values():
                    label.config(text=label.cget('text').split(':')[0] + ': -')
                return

            lr = self.analyzer.model_results['lr']
            rf = self.analyzer.model_results['rf']
            self.model_summary_label.config(text='Mô hình được huấn luyện với dữ liệu đã chọn. Xem kết quả bên dưới.')
            self.lr_metrics_labels['RMSE'].config(text=f'RMSE: {lr["rmse"]:.4f}')
            self.lr_metrics_labels['MAE'].config(text=f'MAE: {lr["mae"]:.4f}')
            self.lr_metrics_labels['R²'].config(text=f'R²: {lr["r2"]:.4f}')
            self.rf_metrics_labels['RMSE'].config(text=f'RMSE: {rf["rmse"]:.4f}')
            self.rf_metrics_labels['MAE'].config(text=f'MAE: {rf["mae"]:.4f}')
            self.rf_metrics_labels['R²'].config(text=f'R²: {rf["r2"]:.4f}')
            self.best_model_label.config(text=f'Mô hình phù hợp nhất: {self.analyzer.model_results["best"]}')
        except Exception as e:
            logging.error(f'Error in update_model_metrics: {e}', exc_info=True)
            messagebox.showerror('Lỗi cập nhật mô hình', f'Lỗi khi cập nhật thông tin mô hình: {e}')

    def set_target_from_ui(self):
        if not self.target_selector:
            messagebox.showinfo('Không có lựa chọn', 'Vui lòng chọn file trước để lấy danh sách cột số.')
            return
        col = self.target_selector.get()
        if not col:
            messagebox.showwarning('Chưa chọn', 'Vui lòng chọn một cột làm biến mục tiêu.')
            return
        self.analyzer.target_col = col
        try:
            self.analyzer.train_models()
            self.update_tabs()
            messagebox.showinfo('Hoàn tất', f'Đã đặt {col} là biến mục tiêu và huấn luyện lại mô hình.')
        except Exception as e:
            logging.error(f'Error in set_target_from_ui: {e}', exc_info=True)
            messagebox.showerror('Lỗi', f'Không thể huấn luyện mô hình với biến mục tiêu {col}: {e}')

    def export_report(self):
        try:
            save_path = filedialog.asksaveasfilename(defaultextension='.xlsx', filetypes=[('Excel files','*.xlsx')], title='Lưu báo cáo Excel')
            if not save_path:
                return
            self.analyzer.export_report(save_path)
            messagebox.showinfo('Hoàn tất', f'Báo cáo đã được lưu: {save_path}')
        except Exception as e:
            logging.error(f'Error in export_report: {e}', exc_info=True)
            messagebox.showerror('Lỗi xuất báo cáo', f'Không thể xuất báo cáo: {e}')

    def get_summary_tab_text(self):
        return '\n'.join([
            'PHAN 1: XU LY DU LIEU',
            '=========================','',
            self.analyzer.get_summary_text(),
            '',
            'PHAN 2: PHAN TICH EDA',
            '=========================','',
            self.analyzer.get_statistics_text(),
            '',
            'PHAN 4: MO HINH VA DU BAO',
            '=========================','',
            self.analyzer.get_model_text(),
        ])

    def get_eda_tab_text(self):
        return '\n'.join([
            'Thong ke va phan tich:',
            '=====================','',
            self.analyzer.get_statistics_text(),
            '',
            self.analyzer.get_correlation_text(),
            '',
            self.analyzer.get_outliers_text(),
        ])

    def display_plot(self, name):
        try:
            target_frame = self.plot_frame_model if name in ('Dự báo mô hình', 'Độ quan trọng biến') else self.plot_frame
            if self.canvas:
                self.canvas.get_tk_widget().destroy()
            fig = self.plot_functions[name]()
            self.canvas = FigureCanvasTkAgg(fig, master=target_frame)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(fill='both', expand=True)
            plt.close(fig)
        except Exception as e:
            logging.error(f'Error in display_plot for {name}: {e}', exc_info=True)
            messagebox.showerror('Lỗi hiển thị biểu đồ', f'Không thể hiển thị biểu đồ {name}: {e}')

if __name__ == '__main__':
    root = tk.Tk()
    ScoreApp(root)
    root.mainloop()
