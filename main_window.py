from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QComboBox, QSpinBox, QDoubleSpinBox, QGroupBox, QFileDialog, QMessageBox,
    QTabWidget, QSplitter, QProgressBar, QTextEdit, QScrollArea, QFrame,
    QSizePolicy, QGridLayout
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QFont, QPalette, QColor
import numpy as np
import os
from image_processor import ImageProcessor
from filters import Filters
from helpers import convert_cv_qt, create_test_images, load_image, save_image

class ProcessingThread(QThread):
    finished = pyqtSignal(object)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, processor, method, **kwargs):
        super().__init__()
        self.processor = processor
        self.method = method
        self.kwargs = kwargs

    def run(self):
        try:
            result = getattr(self.processor, self.method)(**self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_image = None
        self.original_image = None
        self.processor = ImageProcessor()
        self.filters = Filters()
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("🖼️ Image Processor Lab 3 - Обработка изображений")
        self.setGeometry(100, 100, 1400, 900)
        
        self.set_dark_theme()
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)
        
        left_panel = self.create_left_panel()
        left_panel.setMaximumWidth(450)
        
        right_panel = self.create_right_panel()
        
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([400, 1000])
        
        main_layout.addWidget(splitter)
        
    def set_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
                color: #ffffff;
            }
            QWidget {
                background-color: #2b2b2b;
                color: #ffffff;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #555555;
                border-radius: 8px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #88c0d0;
            }
            QPushButton {
                background-color: #4c566a;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5e81ac;
            }
            QPushButton:pressed {
                background-color: #88c0d0;
            }
            QPushButton:disabled {
                background-color: #3b4252;
                color: #666666;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #3b4252;
                color: white;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 4px;
            }
            QLabel {
                color: #d8dee9;
            }
            QTabWidget::pane {
                border: 1px solid #555555;
                background-color: #2b2b2b;
            }
            QTabBar::tab {
                background-color: #3b4252;
                color: white;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #5e81ac;
            }
            QProgressBar {
                border: 1px solid #555555;
                border-radius: 4px;
                text-align: center;
                color: white;
            }
            QProgressBar::chunk {
                background-color: #5e81ac;
            }
        """)
    
    def create_left_panel(self):
        left_panel = QWidget()
        layout = QVBoxLayout()
        left_panel.setLayout(layout)
        
        image_group = QGroupBox("📁 Управление изображениями")
        image_layout = QVBoxLayout()
        
        self.btn_load = QPushButton("📂 Загрузить изображение")
        self.btn_load.clicked.connect(self.load_image)
        
        self.btn_save = QPushButton("💾 Сохранить результат")
        self.btn_save.clicked.connect(self.save_image)
        self.btn_save.setEnabled(False)
        
        self.btn_create_test = QPushButton("🛠️ Создать тестовые изображения")
        self.btn_create_test.clicked.connect(self.create_test_images)
        
        self.btn_reset = QPushButton("🔄 Сбросить к исходному")
        self.btn_reset.clicked.connect(self.reset_image)
        self.btn_reset.setEnabled(False)
        
        image_layout.addWidget(self.btn_load)
        image_layout.addWidget(self.btn_save)
        image_layout.addWidget(self.btn_create_test)
        image_layout.addWidget(self.btn_reset)
        image_group.setLayout(image_layout)
        
        info_group = QGroupBox("ℹ️ Информация")
        info_layout = QVBoxLayout()
        self.info_text = QTextEdit()
        self.info_text.setMaximumHeight(150)
        self.info_text.setReadOnly(True)
        info_layout.addWidget(self.info_text)
        info_group.setLayout(info_layout)
        
        self.tabs = QTabWidget()
        self.create_filters_tab()
        self.create_threshold_tab()
        
        layout.addWidget(image_group)
        layout.addWidget(info_group)
        layout.addWidget(self.tabs)
        layout.addStretch()
        
        return left_panel
    
    def create_right_panel(self):
        right_panel = QWidget()
        layout = QVBoxLayout()
        right_panel.setLayout(layout)
        
        comparison_group = QGroupBox("👁️ Сравнение изображений")
        comparison_layout = QGridLayout()
        
        orig_frame = QFrame()
        orig_layout = QVBoxLayout()
        orig_label = QLabel("Исходное изображение")
        orig_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_original = QLabel()
        self.lbl_original.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_original.setMinimumSize(500, 400)
        self.lbl_original.setStyleSheet("border: 2px solid #555555; background-color: #1e1e1e;")
        self.lbl_original.setText("Загрузите изображение")
        orig_layout.addWidget(orig_label)
        orig_layout.addWidget(self.lbl_original)
        orig_frame.setLayout(orig_layout)
        
        proc_frame = QFrame()
        proc_layout = QVBoxLayout()
        proc_label = QLabel("Обработанное изображение")
        proc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_processed = QLabel()
        self.lbl_processed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_processed.setMinimumSize(500, 400)
        self.lbl_processed.setStyleSheet("border: 2px solid #555555; background-color: #1e1e1e;")
        self.lbl_processed.setText("Результат появится здесь")
        proc_layout.addWidget(proc_label)
        proc_layout.addWidget(self.lbl_processed)
        proc_frame.setLayout(proc_layout)
        
        comparison_layout.addWidget(orig_frame, 0, 0)
        comparison_layout.addWidget(proc_frame, 0, 1)
        comparison_group.setLayout(comparison_layout)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        
        layout.addWidget(comparison_group)
        layout.addWidget(self.progress_bar)
        
        return right_panel
    
    def create_filters_tab(self):
        filters_tab = QWidget()
        layout = QVBoxLayout()
        
        filter_group = QGroupBox("🔍 Низкочастотные фильтры (Сглаживание)")
        filter_layout = QVBoxLayout()
        
        filter_layout.addWidget(QLabel("🎛️ Тип фильтра:"))
        self.cmb_filter = QComboBox()
        self.cmb_filter.addItems(["📊 Усредняющий фильтр", "🌊 Фильтр Гаусса", "📈 Медианный фильтр"])
        
        params_layout = QGridLayout()
        params_layout.addWidget(QLabel("📏 Размер ядра:"), 0, 0)
        self.spn_kernel_size = QSpinBox()
        self.spn_kernel_size.setRange(3, 15)
        self.spn_kernel_size.setSingleStep(2)
        self.spn_kernel_size.setValue(3)
        params_layout.addWidget(self.spn_kernel_size, 0, 1)
        
        params_layout.addWidget(QLabel("σ (Гаусс):"), 1, 0)
        self.spn_sigma = QDoubleSpinBox()
        self.spn_sigma.setRange(0.1, 10.0)
        self.spn_sigma.setSingleStep(0.1)
        self.spn_sigma.setValue(1.0)
        params_layout.addWidget(self.spn_sigma, 1, 1)
        
        self.btn_apply_filter = QPushButton("⚡ Применить фильтр")
        self.btn_apply_filter.clicked.connect(self.apply_filter)
        
        filter_layout.addWidget(self.cmb_filter)
        filter_layout.addLayout(params_layout)
        filter_layout.addWidget(self.btn_apply_filter)
        
        desc_label = QLabel(
            "💡 <b>Усредняющий</b> - равномерное сглаживание<br>"
            "💡 <b>Гаусса</b> - сглаживание с сохранением границ<br>"
            "💡 <b>Медианный</b> - удаление шума 'соли и перца'"
        )
        desc_label.setWordWrap(True)
        filter_layout.addWidget(desc_label)
        
        filter_group.setLayout(filter_layout)
        layout.addWidget(filter_group)
        filters_tab.setLayout(layout)
        self.tabs.addTab(filters_tab, "🔍 Сглаживание")
    
    def create_threshold_tab(self):
        threshold_tab = QWidget()
        layout = QVBoxLayout()
        
        global_group = QGroupBox("🌐 Глобальная пороговая обработка")
        global_layout = QVBoxLayout()
        
        global_layout.addWidget(QLabel("🔧 Метод:"))
        self.cmb_global_method = QComboBox()
        self.cmb_global_method.addItems(["📊 Метод Оцу", "🔄 Итеративный метод"])
        
        self.btn_global_threshold = QPushButton("⚡ Применить глобальный порог")
        self.btn_global_threshold.clicked.connect(self.apply_global_threshold)
        
        global_layout.addWidget(self.cmb_global_method)
        global_layout.addWidget(self.btn_global_threshold)
        
        desc_global = QLabel(
            "💡 <b>Оцу</b> - автоматический выбор оптимального порога<br>"
            "💡 <b>Итеративный</b> - пошаговое уточнение порога"
        )
        desc_global.setWordWrap(True)
        global_layout.addWidget(desc_global)
        
        global_group.setLayout(global_layout)
        
        adaptive_group = QGroupBox("🎯 Адаптивная пороговая обработка")
        adaptive_layout = QGridLayout()
        
        adaptive_layout.addWidget(QLabel("📐 Размер блока:"), 0, 0)
        self.spn_block_size = QSpinBox()
        self.spn_block_size.setRange(3, 51)
        self.spn_block_size.setSingleStep(2)
        self.spn_block_size.setValue(15)
        adaptive_layout.addWidget(self.spn_block_size, 0, 1)
        
        adaptive_layout.addWidget(QLabel("🎛️ Константа C:"), 1, 0)
        self.spn_constant = QSpinBox()
        self.spn_constant.setRange(0, 30)
        self.spn_constant.setValue(5)
        adaptive_layout.addWidget(self.spn_constant, 1, 1)
        
        self.btn_adaptive_threshold = QPushButton("⚡ Применить адаптивный порог")
        self.btn_adaptive_threshold.clicked.connect(self.apply_adaptive_threshold)
        adaptive_layout.addWidget(self.btn_adaptive_threshold, 2, 0, 1, 2)
        
        desc_adaptive = QLabel("💡 Для изображений с неравномерным освещением")
        desc_adaptive.setWordWrap(True)
        adaptive_layout.addWidget(desc_adaptive, 3, 0, 1, 2)
        
        adaptive_group.setLayout(adaptive_layout)
        
        layout.addWidget(global_group)
        layout.addWidget(adaptive_group)
        layout.addStretch()
        
        threshold_tab.setLayout(layout)
        self.tabs.addTab(threshold_tab, "🎯 Пороговая обработка")
    
    def update_info(self, message: str):
        self.info_text.append(f"• {message}")
    
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выберите изображение", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff);;All Files (*)"
        )
        
        if file_path:
            try:
                self.current_image = load_image(file_path)
                if self.current_image is not None:
                    self.original_image = self.current_image.copy()
                    self.display_images()
                    self.btn_save.setEnabled(True)
                    self.btn_reset.setEnabled(True)
                    
                    height, width = self.current_image.shape[:2]
                    channels = self.current_image.shape[2] if len(self.current_image.shape) == 3 else 1
                    self.update_info(f"Загружено изображение: {width}x{height}, каналов: {channels}")
                else:
                    QMessageBox.warning(self, "Ошибка", "Не удалось загрузить изображение")
            except Exception as e:
                QMessageBox.warning(self, "Ошибка", f"Ошибка загрузки: {str(e)}")
    
    def save_image(self):
        if self.current_image is None:
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить изображение", "processed_image.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)"
        )
        
        if file_path:
            success = save_image(self.current_image, file_path)
            if success:
                QMessageBox.information(self, "Успех", "Изображение сохранено")
                self.update_info(f"Изображение сохранено: {file_path}")
            else:
                QMessageBox.warning(self, "Ошибка", "Не удалось сохранить изображение")
    
    def create_test_images(self):
        try:
            create_test_images()
            QMessageBox.information(self, "Успех", "Тестовые изображения созданы в папке 'test_images'")
            self.update_info("Созданы тестовые изображения")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Ошибка создания тестовых изображений: {str(e)}")
    
    def reset_image(self):
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.display_images()
            self.update_info("Изображение сброшено к исходному")
    
    def display_images(self):
        if self.original_image is not None:
            pixmap_original = convert_cv_qt(self.original_image)
            self.lbl_original.setPixmap(pixmap_original.scaled(
                500, 400, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))
        
        if self.current_image is not None:
            pixmap_processed = convert_cv_qt(self.current_image)
            self.lbl_processed.setPixmap(pixmap_processed.scaled(
                500, 400, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))
    
    def apply_filter(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Ошибка", "Сначала загрузите изображение")
            return
        
        kernel_size = self.spn_kernel_size.value()
        sigma = self.spn_sigma.value()
        filter_type = self.cmb_filter.currentIndex()
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(50)
        
        try:
            if filter_type == 0: 
                result = self.filters.average_filter(self.current_image, kernel_size)
                self.update_info(f"Применен усредняющий фильтр (ядро: {kernel_size})")
            elif filter_type == 1:
                result = self.filters.gaussian_filter(self.current_image, kernel_size, sigma)
                self.update_info(f"Применен фильтр Гаусса (ядро: {kernel_size}, σ: {sigma})")
            elif filter_type == 2: 
                result = self.filters.median_filter(self.current_image, kernel_size)
                self.update_info(f"Применен медианный фильтр (ядро: {kernel_size})")
            
            self.current_image = result
            self.display_images()
            
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Ошибка при применении фильтра: {str(e)}")
            self.update_info(f"Ошибка фильтра: {str(e)}")
        finally:
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(False)
    
    def apply_global_threshold(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Ошибка", "Сначала загрузите изображение")
            return
        
        method = self.cmb_global_method.currentIndex()
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(50)
        
        try:
            if method == 0:
                threshold, result = self.processor.otsu_threshold(self.current_image)
                self.update_info(f"Применен метод Оцу (порог: {threshold:.1f})")
            else: 
                result = self.processor.iterative_threshold(self.current_image)
                self.update_info("Применен итеративный метод")
            
            self.current_image = result
            self.display_images()
            
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Ошибка при пороговой обработке: {str(e)}")
            self.update_info(f"Ошибка пороговой обработки: {str(e)}")
        finally:
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(False)
    
    def apply_adaptive_threshold(self):
        if self.current_image is None:
            QMessageBox.warning(self, "Ошибка", "Сначала загрузите изображение")
            return
        
        block_size = self.spn_block_size.value()
        constant = self.spn_constant.value()
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(50)
        
        try:
            result = self.processor.adaptive_threshold(self.current_image, block_size, constant)
            self.current_image = result
            self.display_images()
            self.update_info(f"Применена адаптивная пороговая обработка (блок: {block_size}, C: {constant})")
            
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Ошибка при адаптивной пороговой обработке: {str(e)}")
            self.update_info(f"Ошибка адаптивной обработки: {str(e)}")
        finally:
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(False)