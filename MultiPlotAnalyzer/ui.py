import ast
import json
import os
import traceback

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QTabWidget, QTableView, QHeaderView, QApplication, QAbstractItemView,
    QPushButton, QStackedWidget, QSplitter, QTreeWidget, QTreeWidgetItem,
    QLineEdit, QCheckBox, QGroupBox, QFormLayout, QListWidget, QListWidgetItem,
    QSizePolicy, QInputDialog, QMenu, QAction, QFileDialog, QDialog,
    QTextEdit, QToolButton, QComboBox, QTabBar, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QAbstractTableModel, QModelIndex
from PyQt5.QtGui import QDragEnterEvent, QDropEvent, QFont, QColor, QPixmap, QIcon
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from difflib import SequenceMatcher

from data_processor import load_data, remove_duplicate_time, _move_column_to_front
from config import (
    MAX_TABS, CURSOR_PICK_RADIUS, COLORS_POOL1, COLORS_POOL2, DEFAULT_Y1_TITLE, DEFAULT_Y2_TITLE,
    LINE_WIDTH_DEFAULT, MAX_UNDO_STEPS, CURSOR_FONT_SIZE, LEGEND_FONT_SIZE, FUZZY_MATCH_THRESHOLD,
)
from __init__ import __version__

DEFAULT_CANVAS_ROLE = Qt.UserRole + 1


def _get_display_name(col):
    if isinstance(col, tuple):
        return str(col[0])
    return str(col)


def _find_time_column(df):
    for col in df.columns:
        name = _get_display_name(col)
        if '点火时间' in name:
            return col
    for col in df.columns:
        name = _get_display_name(col)
        if '时间' in name or 'time' in name.lower():
            return col
    return None


def _get_code_name(col):
    if isinstance(col, tuple) and len(col) > 1:
        code = str(col[1])
        if code and code != 'nan':
            return code
    return None


def _find_column_by_display_name(df, display_name):
    for col in df.columns:
        if _get_display_name(col) == display_name:
            return col
    return None


class PandasModel(QAbstractTableModel):
    def __init__(self, df):
        super().__init__()
        self._df = df

    def rowCount(self, parent=QModelIndex()):
        return self._df.shape[0]

    def columnCount(self, parent=QModelIndex()):
        return self._df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role != Qt.DisplayRole:
            return None
        val = self._df.iloc[index.row(), index.column()]
        if isinstance(val, float) and not pd.isna(val):
            return f'{val:.6g}'
        return str(val) if val is not None else ''

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            col = self._df.columns[section]
            if isinstance(col, tuple):
                return '\n'.join(str(c) for c in col)
            return str(col)
        return str(section + 1)


class DropArea(QLabel):
    file_dropped = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setText('请拖入文件\n（支持 .txt / .csv / .xlsx / .xls，最多5个）')
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(60)
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #aaa;
                border-radius: 6px;
                background-color: #f8f8f8;
                font-size: 11pt;
                color: #888;
                padding: 8px;
            }
        """)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setStyleSheet(self.styleSheet().replace(
                'background-color: #f8f8f8;',
                'background-color: #e0f0ff;'
            ))

    def dragLeaveEvent(self, event):
        self.setStyleSheet(self.styleSheet().replace(
            'background-color: #e0f0ff;',
            'background-color: #f8f8f8;'
        ))

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet(self.styleSheet().replace(
            'background-color: #e0f0ff;',
            'background-color: #f8f8f8;'
        ))
        for url in event.mimeData().urls():
            filepath = url.toLocalFile()
            _, ext = os.path.splitext(filepath)
            if ext.lower() in ('.txt', '.csv', '.xlsx', '.xls'):
                self.file_dropped.emit(filepath)


class DataTab(QWidget):
    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.df = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        info = QLabel(f'文件: {self.filename}  |  加载中...')
        info.setStyleSheet('padding: 4px; font-size: 9pt; color: #555;')
        layout.addWidget(info)
        self.info_label = info

        self.table = QTableView()
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        layout.addWidget(self.table)

    def load_and_display(self):
        try:
            _, ext = os.path.splitext(self.filepath)
            df = load_data(self.filepath)

            if ext.lower() in ('.txt', '.csv'):
                time_col = _find_time_column(df)
                if time_col is not None:
                    df = remove_duplicate_time(df, time_col)
                    df = _move_column_to_front(df, time_col)

            self.df = df
            model = PandasModel(df)
            self.table.setModel(model)
            self.table.resizeColumnsToContents()

            if ext.lower() in ('.xlsx', '.xls'):
                self.table.verticalHeader().setDefaultSectionSize(30)

            self.info_label.setText(
                f'文件: {self.filename}  |  {df.shape[0]} 行 × {df.shape[1]} 列'
            )
        except Exception as e:
            self.info_label.setText(f'文件: {self.filename}  |  读取失败: {e}')


_SAFE_FUNCS = {
    'sqrt': np.sqrt, 'abs': np.abs, 'sin': np.sin, 'cos': np.cos,
    'tan': np.tan, 'log': np.log, 'log10': np.log10, 'exp': np.exp,
    'square': np.square, 'sign': np.sign, 'min': np.minimum,
    'max': np.maximum, 'clip': np.clip,
}

_ALLOWED_NODES = (
    ast.Expression, ast.Module, ast.BinOp, ast.UnaryOp, ast.Name,
    ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Call, ast.Constant,
    ast.Attribute, ast.Compare, ast.BoolOp, ast.And, ast.Or, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
)


def _validate_expression(expr):
    try:
        tree = ast.parse(expr, mode='eval')
    except SyntaxError:
        return False, '语法错误'
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return False, f'不允许的语法: {type(node).__name__}'
    return True, None


def _extract_names(expr):
    try:
        tree = ast.parse(expr, mode='eval')
    except SyntaxError:
        return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


class CustomFormula:
    def __init__(self, result_name, expression, variables):
        self.result_name = result_name
        self.expression = expression
        self.variables = variables

    def description(self):
        parts = [f'{alias}={fn[:12]}:{col}' for alias, (fn, col) in self.variables.items()]
        return f'{self.expression}  |  {"  ".join(parts)}'


class FormulaDialog(QDialog):
    def __init__(self, data_tabs, parent=None, formula=None, match_info=None):
        super().__init__(parent)
        self.setWindowTitle('编辑公式' if formula else '添加公式')
        self.setMinimumWidth(620)
        self.setMinimumHeight(420)
        self._data_tabs = data_tabs
        self.result_formula = None
        self._var_rows = []
        self._match_info = match_info or {}
        self._init_ui()
        if formula:
            self._load_formula(formula)
        self._on_var_add()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        var_box = QGroupBox('变量声明（别名 → 文件:传感器）')
        var_layout = QVBoxLayout(var_box)

        var_btns = QHBoxLayout()
        btn_add_var = QPushButton('+ 添加变量')
        btn_add_var.setAutoDefault(False)
        btn_add_var.clicked.connect(self._on_var_add)
        var_btns.addWidget(btn_add_var)
        btn_del_var = QPushButton('- 删除最后一行')
        btn_del_var.setAutoDefault(False)
        btn_del_var.clicked.connect(self._on_var_del)
        var_btns.addWidget(btn_del_var)
        var_btns.addStretch()
        var_layout.addLayout(var_btns)

        self.var_container = QWidget()
        self.var_container_layout = QVBoxLayout(self.var_container)
        self.var_container_layout.setContentsMargins(0, 0, 0, 0)
        self.var_container_layout.setSpacing(4)
        var_layout.addWidget(self.var_container)

        layout.addWidget(var_box)

        expr_layout = QHBoxLayout()
        expr_layout.addWidget(QLabel('表达式:'))
        self.edit_expr = QLineEdit()
        self.edit_expr.setPlaceholderText('例: (a + b) / c   或   a * 2 + 10')
        expr_layout.addWidget(self.edit_expr, 1)
        layout.addLayout(expr_layout)

        self.lbl_hint = QLabel('支持: + - * / // % ** 以及 sqrt abs sin cos tan log log10 exp square sign min max clip')
        self.lbl_hint.setStyleSheet('color: #888; font-size: 8pt;')
        self.lbl_hint.setWordWrap(True)
        layout.addWidget(self.lbl_hint)

        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel('结果名称:'))
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText('请输入结果列名')
        name_layout.addWidget(self.edit_name)
        layout.addLayout(name_layout)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_ok = QPushButton('确定')
        btn_ok.setDefault(True)
        btn_ok.clicked.connect(self._on_ok)
        btn_layout.addWidget(btn_ok)
        btn_cancel = QPushButton('取消')
        btn_cancel.setAutoDefault(False)
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)

    def _on_var_add(self):
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)

        edit_alias = QLineEdit()
        edit_alias.setFixedWidth(50)
        edit_alias.setPlaceholderText('a')
        row_layout.addWidget(edit_alias)

        cb_file = QComboBox()
        cb_file.setMinimumWidth(140)
        for tab in self._data_tabs:
            if tab.df is not None:
                cb_file.addItem(tab.filename, tab)
        row_layout.addWidget(cb_file)

        cb_col = QComboBox()
        cb_col.setEditable(True)
        cb_col.setInsertPolicy(QComboBox.NoInsert)
        cb_col.setMinimumWidth(160)
        cb_col.lineEdit().setPlaceholderText('搜索传感器...')
        cb_col.lineEdit().textChanged.connect(
            lambda text, c=cb_col: self._filter_sensor_combo(c, text))
        if cb_file.count() > 0:
            self._fill_cols(cb_file, cb_col, 0)
        row_layout.addWidget(cb_col)

        cb_file.currentIndexChanged.connect(
            lambda idx, f=cb_file, c=cb_col: self._fill_cols(f, c, idx))

        self.var_container_layout.addWidget(row)
        self._var_rows.append((row, edit_alias, cb_file, cb_col))

    def _on_var_del(self):
        if not self._var_rows:
            return
        row, _, _, _ = self._var_rows.pop()
        row.setParent(None)

    def _fill_cols(self, cb_file, cb_col, idx):
        cb_col.lineEdit().blockSignals(True)
        cb_col.clear()
        tab = cb_file.itemData(idx)
        if tab is None or tab.df is None:
            cb_col.lineEdit().blockSignals(False)
            return

        row_alias = None
        for _, edit_alias, _, comp in self._var_rows:
            if comp is cb_col:
                row_alias = edit_alias.text().strip()
                break

        all_items = []
        for col in tab.df.columns:
            name = _get_display_name(col)
            if '时间' in name or 'time' in name.lower():
                continue
            code = _get_code_name(col)
            display = f'{name} ({code})' if code else name
            all_items.append((display, name))
        self._add_sensor_items_to_combo(cb_col, all_items, row_alias)
        cb_col.setProperty('_all_items', all_items)
        cb_col.setCurrentIndex(-1)
        cb_col.setEditText('')
        cb_col.lineEdit().blockSignals(False)

    def _filter_sensor_combo(self, cb_col, text):
        all_items = cb_col.property('_all_items')
        if all_items is None:
            return
        row_alias = None
        for _, edit_alias, _, comp in self._var_rows:
            if comp is cb_col:
                row_alias = edit_alias.text().strip()
                break

        current_text = cb_col.lineEdit().text()
        cursor_pos = cb_col.lineEdit().cursorPosition()

        cb_col.blockSignals(True)
        cb_col.lineEdit().blockSignals(True)
        cb_col.clear()
        keyword = text.strip().lower()
        self._add_sensor_items_to_combo(cb_col, all_items, row_alias, keyword)
        cb_col.lineEdit().setText(current_text)
        cb_col.lineEdit().setCursorPosition(cursor_pos)
        cb_col.blockSignals(False)
        cb_col.lineEdit().blockSignals(False)

    def _add_sensor_items_to_combo(self, cb_col, all_items, row_alias, keyword=None):
        for display, name in all_items:
            if keyword and keyword not in display.lower():
                continue
            item_color = None
            if row_alias and row_alias in self._match_info:
                status = self._match_info[row_alias]
                if status == 'error':
                    item_color = QColor('#cc0000')
                elif status == 'fuzzy':
                    item_color = QColor('#2e7d32')
            if item_color:
                pix = QPixmap(16, 16)
                pix.fill(item_color)
                cb_col.addItem(QIcon(pix), display, name)
            else:
                cb_col.addItem(display, name)

    def _collect_variables(self):
        variables = {}
        for _, edit_alias, cb_file, cb_col in self._var_rows:
            alias = edit_alias.text().strip()
            filename = cb_file.currentText()
            col_data = cb_col.currentData()
            col_text = cb_col.currentText().strip()
            if alias and filename and (col_data or col_text):
                variables[alias] = (filename, col_data if col_data else col_text)
        return variables

    def _load_formula(self, f):
        self.edit_expr.setText(f.expression)
        self.edit_name.setText(f.result_name)
        while self._var_rows:
            self._on_var_del()
        for alias, (fn, col) in f.variables.items():
            self._on_var_add()
            _, edit_alias, cb_file, cb_col = self._var_rows[-1]
            edit_alias.setText(alias)
            for i in range(cb_file.count()):
                if cb_file.itemText(i) == fn:
                    cb_file.setCurrentIndex(i)
                    break
            for i in range(cb_col.count()):
                if cb_col.itemData(i) == col:
                    cb_col.setCurrentIndex(i)
                    break

    def _on_ok(self):
        variables = self._collect_variables()
        if not variables:
            return
        expr = self.edit_expr.text().strip()
        if not expr:
            return
        ok, err = _validate_expression(expr)
        if not ok:
            QMessageBox.warning(self, '表达式错误', err)
            return
        used = _extract_names(expr)
        known = set(variables.keys()) | set(_SAFE_FUNCS.keys())
        missing = used - known - {'True', 'False', 'None'}
        if missing:
            QMessageBox.warning(
                self, '变量未声明',
                f'表达式中使用了未声明的变量: {", ".join(sorted(missing))}')
            return
        name = self.edit_name.text().strip()
        if not name:
            return
        self.result_formula = CustomFormula(name, expr, variables)
        self.accept()


class CustomTab(QWidget):
    def __init__(self, data_tabs_ref=None):
        super().__init__()
        self.filename = '自定义'
        self.filepath = '__custom__'
        self.df = pd.DataFrame()
        self.formulas = []
        self._data_tabs_ref = data_tabs_ref
        self.column_match_status = {}
        self._formula_item_error = set()
        self._formula_item_fuzzy = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.info_label = QLabel('自定义计算表  |  通过已加载文件的数据进行时间对齐的数学运算')
        self.info_label.setStyleSheet('padding: 4px; font-size: 9pt; color: #555;')
        layout.addWidget(self.info_label)

        btn_bar = QHBoxLayout()
        btn_add = QPushButton('添加公式')
        btn_add.clicked.connect(self._add_formula)
        btn_bar.addWidget(btn_add)
        btn_edit = QPushButton('编辑公式')
        btn_edit.clicked.connect(self._edit_formula)
        btn_bar.addWidget(btn_edit)
        btn_del = QPushButton('删除公式')
        btn_del.clicked.connect(self._delete_formula)
        btn_bar.addWidget(btn_del)
        btn_recalc = QPushButton('重算全部')
        btn_recalc.clicked.connect(self.recompute_all)
        btn_bar.addWidget(btn_recalc)
        btn_bar.addStretch()
        layout.addLayout(btn_bar)

        self.formula_list = QTreeWidget()
        self.formula_list.setHeaderLabels(['结果名称', '公式/表达式'])
        self.formula_list.setMaximumHeight(150)
        self.formula_list.setRootIsDecorated(False)
        layout.addWidget(self.formula_list)

        self.table = QTableView()
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        layout.addWidget(self.table)

    def _get_tabs(self):
        return self._data_tabs_ref if self._data_tabs_ref is not None else []

    def _add_formula(self):
        dialog = FormulaDialog(self._get_tabs(), self)
        if dialog.exec_() == QDialog.Accepted:
            if not self._check_cycle(dialog.result_formula, None):
                return
            self.formulas.append(dialog.result_formula)
            self.recompute_all()

    def _edit_formula(self):
        item = self.formula_list.currentItem()
        if item is None:
            return
        idx = self.formula_list.indexOfTopLevelItem(item)
        if idx < 0 or idx >= len(self.formulas):
            return
        match_info = self.column_match_status.get(idx)
        dialog = FormulaDialog(self._get_tabs(), self, self.formulas[idx], match_info)
        if dialog.exec_() == QDialog.Accepted:
            if not self._check_cycle(dialog.result_formula, idx):
                return
            self.formulas[idx] = dialog.result_formula
            self.column_match_status.pop(idx, None)
            self._formula_item_error.discard(idx)
            self._formula_item_fuzzy.discard(idx)
            self.recompute_all()

    def _delete_formula(self):
        item = self.formula_list.currentItem()
        if item is None:
            return
        idx = self.formula_list.indexOfTopLevelItem(item)
        if idx < 0 or idx >= len(self.formulas):
            return
        del self.formulas[idx]
        self.column_match_status.pop(idx, None)
        shifted = {}
        for old_idx, status in self.column_match_status.items():
            shifted[old_idx - 1 if old_idx > idx else old_idx] = status
        self.column_match_status = shifted
        self._formula_item_error = {i - 1 if i > idx else i for i in self._formula_item_error if i != idx}
        self._formula_item_fuzzy = {i - 1 if i > idx else i for i in self._formula_item_fuzzy if i != idx}
        self.recompute_all()

    def build_formulas_data(self):
        formulas_data = []
        for f in self.formulas:
            vars_export = {}
            for alias, (filename, col_name) in f.variables.items():
                vars_export[alias] = [filename, col_name]
            formulas_data.append({
                'result_name': f.result_name,
                'expression': f.expression,
                'variables': vars_export
            })
        return formulas_data

    def process_formulas_import(self, formulas_data):

        name_to_tabs = {}
        for tab in self._get_tabs():
            if tab.df is None or tab.filename == '自定义':
                continue
            for col in tab.df.columns:
                name = _get_display_name(col)
                if '时间' in name or 'time' in name.lower():
                    continue
                name_to_tabs.setdefault(name, []).append(tab)

        any_has_error = False
        any_has_fuzzy = False
        imported = []

        for formula_dict in formulas_data:
            result_name = formula_dict.get('result_name', '')
            expression = formula_dict.get('expression', '')
            saved_vars = formula_dict.get('variables', {})

            variables = {}
            var_match_status = {}
            has_error = False

            for alias, var_info in saved_vars.items():
                saved_filename = var_info[0] if len(var_info) > 0 else ''
                col_name = var_info[1] if len(var_info) > 1 else ''

                tabs = name_to_tabs.get(col_name, [])
                if not tabs:
                    has_error = True
                    var_match_status[alias] = 'error'
                    variables[alias] = (saved_filename, col_name)
                elif len(tabs) == 1:
                    tab = tabs[0]
                    if tab.filename != saved_filename:
                        var_match_status[alias] = 'fuzzy'
                        any_has_fuzzy = True
                    variables[alias] = (tab.filename, col_name)
                else:
                    best_tab = None
                    best_score = 0.0
                    for candidate in tabs:
                        score = SequenceMatcher(
                            None, saved_filename.lower(),
                            candidate.filename.lower()).ratio()
                        if score > best_score:
                            best_score = score
                            best_tab = candidate
                    if best_score >= FUZZY_MATCH_THRESHOLD:
                        var_match_status[alias] = 'fuzzy'
                        any_has_fuzzy = True
                        variables[alias] = (best_tab.filename, col_name)
                    else:
                        has_error = True
                        var_match_status[alias] = 'error'
                        variables[alias] = (saved_filename, col_name)

            if has_error:
                any_has_error = True

            formula = CustomFormula(result_name, expression, variables)
            imported.append(formula)
            if var_match_status:
                self.column_match_status[len(imported) - 1] = var_match_status

        self.formulas = imported
        self.recompute_all()
        return any_has_error, any_has_fuzzy

    def _check_cycle(self, new_formula, edit_index):
        formulas = list(self.formulas)
        if edit_index is not None:
            formulas[edit_index] = new_formula
        else:
            formulas.append(new_formula)

        deps = {}
        for f in formulas:
            refs = []
            for fn, col in f.variables.values():
                if fn == '自定义':
                    refs.append(col)
            deps[f.result_name] = refs

        WHITE, GRAY, BLACK = 0, 1, 2
        color = {f.result_name: WHITE for f in formulas}
        path = []

        def dfs(name):
            color[name] = GRAY
            path.append(name)
            for dep in deps.get(name, []):
                if color.get(dep) == GRAY:
                    cycle_start = path.index(dep)
                    cycle_path = ' → '.join(path[cycle_start:] + [dep])
                    return cycle_path
                if color.get(dep) == WHITE and dep in deps:
                    result = dfs(dep)
                    if result:
                        return result
            path.pop()
            color[name] = BLACK
            return None

        cycle = dfs(new_formula.result_name)
        if cycle:
            QMessageBox.warning(
                self, '循环依赖',
                f'检测到公式之间形成了循环引用：\n\n{cycle}\n\n'
                f'请修改公式消除循环依赖后重试。')
            return False
        return True

    def recompute_all(self):
        self.formula_list.clear()
        self._formula_item_error.clear()
        self._formula_item_fuzzy.clear()
        results = {}

        error_color = QColor('#cc0000')
        fuzzy_color = QColor('#2e7d32')

        for i, f in enumerate(self.formulas):
            item = QTreeWidgetItem([f.result_name, f.description()])
            self.formula_list.addTopLevelItem(item)
            has_error = False
            has_fuzzy = False
            if i in self.column_match_status:
                for status in self.column_match_status[i].values():
                    if status == 'error':
                        has_error = True
                    elif status == 'fuzzy':
                        has_fuzzy = True

            try:
                time_vals, result_vals = self._compute_formula(f, results)
                if time_vals is not None and len(time_vals) > 0:
                    results[f.result_name] = (time_vals, result_vals)
                else:
                    has_error = True
                    item.setToolTip(1, '计算失败：源数据缺失或表达式错误')
            except Exception as e:
                has_error = True
                item.setToolTip(1, str(e))

            if has_error:
                item.setForeground(0, error_color)
                item.setForeground(1, error_color)
                self._formula_item_error.add(i)
            elif has_fuzzy:
                item.setForeground(0, fuzzy_color)
                item.setForeground(1, fuzzy_color)
                self._formula_item_fuzzy.add(i)

        if results:
            merged_time = self._build_merged_time(results)
            df_data = {'时间': merged_time}
            for name, (src_time, src_vals) in results.items():
                interp_vals = np.interp(merged_time, src_time, src_vals)
                df_data[name] = interp_vals
            self.df = pd.DataFrame(df_data)
        else:
            self.df = pd.DataFrame()

        self.table.setModel(PandasModel(self.df))
        self.table.resizeColumnsToContents()
        count = len(self.df)
        self.info_label.setText(
            f'自定义计算表  |  {len(self.formulas)} 个公式  |  {count} 行'
        )

    def _build_merged_time(self, results):
        all_times = set()
        for t, _ in results.values():
            all_times.update(t)
        return np.array(sorted(all_times))

    def _load_variable(self, filename, col_name):
        tabs = self._get_tabs()
        for tab in tabs:
            if tab.filename == filename and tab.df is not None:
                time_col = _find_time_column(tab.df)
                col = _find_column_by_display_name(tab.df, col_name)
                if time_col is None or col is None:
                    return None, None
                x = tab.df[time_col].to_numpy(dtype=float)
                y = tab.df[col].to_numpy(dtype=float)
                mask = ~(np.isnan(x) | np.isnan(y))
                x, y = x[mask], y[mask]
                if len(x) == 0:
                    return None, None
                return x, y
        return None, None

    def _compute_formula(self, f, prior_results=None):
        prior_results = prior_results or {}
        alias_data = {}

        for alias, (filename, col_name) in f.variables.items():
            if col_name in prior_results and filename == '自定义':
                src_time, src_vals = prior_results[col_name]
                alias_data[alias] = (src_time, src_vals)
                continue
            x, y = self._load_variable(filename, col_name)
            if x is None:
                raise ValueError(f'无法加载变量 {alias}={filename}:{col_name}')
            alias_data[alias] = (x, y)

        all_times = set()
        for t, _ in alias_data.values():
            all_times.update(t)
        common_time = np.array(sorted(all_times))

        eval_env = {}
        for alias, (src_time, src_vals) in alias_data.items():
            if len(common_time) > 1:
                interp_vals = np.interp(common_time, src_time, src_vals)
            else:
                interp_vals = np.full(len(common_time), src_vals[0]) if len(src_vals) > 0 else np.array([])
            eval_env[alias] = interp_vals

        eval_env.update(_SAFE_FUNCS)
        eval_env['np'] = np

        code = compile(f.expression, '<formula>', 'eval')
        with np.errstate(divide='ignore', invalid='ignore'):
            result = eval(code, {"__builtins__": {}}, eval_env)

        if isinstance(result, np.ndarray):
            valid = ~np.isnan(result)
            return common_time[valid], result[valid]
        return common_time, np.full(len(common_time), float(result))


class PlotToolbar(QGroupBox):
    mode_changed = pyqtSignal(str)

    MODE_NONE = 'none'
    MODE_ZOOM = 'zoom'
    MODE_CURSOR = 'cursor'
    MODE_FLUCTUATION = 'fluctuation'

    def __init__(self):
        super().__init__('工具')
        self.setSizePolicy(
            self.sizePolicy().horizontalPolicy(),
            self.sizePolicy().Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        self._buttons = {}

        btn_home = QPushButton('还原')
        btn_home.clicked.connect(lambda: self.mode_changed.emit('home'))
        layout.addWidget(btn_home)
        self._buttons['home'] = btn_home

        btn_zoom = QPushButton('框选放大')
        btn_zoom.setCheckable(True)
        btn_zoom.clicked.connect(lambda: self._set_mode(self.MODE_ZOOM))
        layout.addWidget(btn_zoom)
        self._buttons['zoom'] = btn_zoom

        btn_cursor = QPushButton('数据游标')
        btn_cursor.setCheckable(True)
        btn_cursor.clicked.connect(lambda: self._set_mode(self.MODE_CURSOR))
        layout.addWidget(btn_cursor)
        self._buttons['cursor'] = btn_cursor

        btn_fluctuation = QPushButton('波动范围')
        btn_fluctuation.setCheckable(True)
        btn_fluctuation.clicked.connect(lambda: self._set_mode(self.MODE_FLUCTUATION))
        layout.addWidget(btn_fluctuation)
        self._buttons['fluctuation'] = btn_fluctuation

        btn_save = QPushButton('保存')
        btn_save.clicked.connect(lambda: self.mode_changed.emit('save'))
        layout.addWidget(btn_save)
        self._buttons['save'] = btn_save

        layout.addStretch()
        self._current_mode = self.MODE_NONE

        for btn in self._buttons.values():
            btn.setMinimumHeight(28)
            btn.setStyleSheet('font-size: 9pt; padding: 2px 10px;')

    TOGGLE_MODES = [MODE_ZOOM, MODE_CURSOR, MODE_FLUCTUATION]

    def _set_mode(self, mode):
        if self._current_mode == mode:
            self._current_mode = self.MODE_NONE
        else:
            self._current_mode = mode
        for m in self.TOGGLE_MODES:
            btn_name = {self.MODE_ZOOM: 'zoom', self.MODE_CURSOR: 'cursor', self.MODE_FLUCTUATION: 'fluctuation'}[m]
            self._buttons[btn_name].setChecked(self._current_mode == m)
        self.mode_changed.emit(self._current_mode)

    def reset_buttons(self):
        self._current_mode = self.MODE_NONE
        for btn_name in ('zoom', 'cursor', 'fluctuation'):
            self._buttons[btn_name].setChecked(False)


class FluctuationDialog(QDialog):
    def __init__(self, x_range, y_range, curves_data, parent=None, y_range_ax2=None):
        super().__init__(parent)
        self.x_range = x_range
        self.y_range = y_range
        self.y_range_ax2 = y_range_ax2
        self.curves_data = curves_data
        self.selected_idx = None
        self.ax2 = None
        self._center_line = None
        self._upper_line = None
        self._lower_line = None
        self._selected_line = None
        self._plotted_lines = []
        self.setWindowTitle('波动范围分析')
        self.setMinimumSize(900, 600)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._init_ui()

    def _init_ui(self):
        layout = QHBoxLayout(self)

        plot_widget = QWidget()
        plot_layout = QVBoxLayout(plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._plot_curves()
        self.canvas.mpl_connect('pick_event', self._on_pick)
        plot_layout.addWidget(self.canvas)
        layout.addWidget(plot_widget, 3)

        right_panel = QWidget()
        right_panel.setMaximumWidth(280)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)

        right_layout.addWidget(QLabel('区域内的曲线:'))
        self.curve_list = QListWidget()
        for i, (x, y, label, color, ax_name) in enumerate(self.curves_data):
            item = QListWidgetItem(f'  {label}')
            item.setData(Qt.UserRole, i)
            item.setForeground(QColor(color))
            self.curve_list.addItem(item)
        self.curve_list.itemClicked.connect(self._on_curve_list_clicked)
        right_layout.addWidget(self.curve_list)

        right_layout.addWidget(QLabel('波动统计:'))
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setMaximumHeight(200)
        self.stats_text.setStyleSheet('font-size: 9pt;')
        right_layout.addWidget(self.stats_text)

        right_layout.addStretch()
        layout.addWidget(right_panel, 1)

    def _plot_curves(self):
        self.ax.clear()
        if self.ax2 is not None:
            self.ax2.clear()
        self._plotted_lines = []
        x0, x1 = self.x_range
        y0, y1 = self.y_range

        has_ax2 = False
        for i, (x, y, label, color, ax_name) in enumerate(self.curves_data):
            mask = (x >= x0) & (x <= x1)
            x_seg = x[mask]
            y_seg = y[mask]
            if len(x_seg) == 0:
                continue
            if ax_name == 'ax2':
                if self.ax2 is None:
                    self.ax2 = self.ax.twinx()
                line, = self.ax2.plot(x_seg, y_seg, label=label, color=color,
                                      linewidth=1.5, picker=5)
                has_ax2 = True
            else:
                line, = self.ax.plot(x_seg, y_seg, label=label, color=color,
                                     linewidth=1.5, picker=5)
            self._plotted_lines.append((line, i, x_seg, y_seg))

        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        if has_ax2 and self.y_range_ax2 is not None:
            self.ax2.set_ylim(self.y_range_ax2)
        self.ax.set_xlabel('时间')
        self.ax.set_ylabel('数值')
        self.ax.grid(True, alpha=0.3)
        self.ax.tick_params(direction='in')
        if self.ax2 is not None:
            self.ax2.tick_params(direction='in')
        self.canvas.draw()

    def _on_pick(self, event):
        artist = event.artist
        for line, idx, x_seg, y_seg in self._plotted_lines:
            if line is artist:
                self._select_curve(idx, x_seg, y_seg, line.get_label(), line.get_color())
                break

    def _on_curve_list_clicked(self, item):
        idx = item.data(Qt.UserRole)
        for line, i, x_seg, y_seg in self._plotted_lines:
            if i == idx:
                self._select_curve(idx, x_seg, y_seg, line.get_label(), line.get_color())
                break

    def _select_curve(self, idx, x_seg, y_seg, label, color):
        self.selected_idx = idx
        is_ax2 = self.curves_data[idx][4] == 'ax2'
        target_ax = self.ax2 if is_ax2 else self.ax

        if self._center_line is not None:
            try:
                self._center_line.remove()
            except Exception:
                pass
            self._center_line = None

        if self._upper_line is not None:
            try:
                self._upper_line.remove()
            except Exception:
                pass
            self._upper_line = None

        if self._lower_line is not None:
            try:
                self._lower_line.remove()
            except Exception:
                pass
            self._lower_line = None

        if self._selected_line is not None:
            try:
                self._selected_line.remove()
            except Exception:
                pass
            self._selected_line = None

        coeffs = np.polyfit(x_seg, y_seg, 1)
        a, b = coeffs
        y_trend = a * x_seg + b

        residuals = y_seg - y_trend
        max_pos = np.max(residuals)
        max_neg = np.min(residuals)
        y_std = np.std(residuals)
        half_range = 2.0 * y_std

        x_mid = (np.min(x_seg) + np.max(x_seg)) / 2.0
        center_val = a * x_mid + b

        y_mean = np.mean(y_seg)

        x0, x1 = self.x_range

        self._selected_line, = target_ax.plot(x_seg, y_seg, color=color,
                                             linewidth=2.5, zorder=10)
        self._center_line, = target_ax.plot(
            [x0, x1], [a * x0 + b, a * x1 + b],
            color='red', linestyle='--', linewidth=1.5, zorder=20)

        self._upper_line, = target_ax.plot(
            [x0, x1], [a * x0 + b + half_range, a * x1 + b + half_range],
            color='red', linestyle=':', linewidth=0.8, alpha=0.6, zorder=20)
        self._lower_line, = target_ax.plot(
            [x0, x1], [a * x0 + b - half_range, a * x1 + b - half_range],
            color='red', linestyle=':', linewidth=0.8, alpha=0.6, zorder=20)

        self.canvas.draw()

        stats = (
            f'曲线: {label}\n'
            f'━━━━━━━━━━━━━━━━\n'
            f'趋势斜率: {a:.6g}\n'
            f'中心值: {center_val:.6f}\n'
            f'波动偏差(2σ): ±{half_range:.6f}\n'
            f'正向极值: +{max_pos:.6f}\n'
            f'负向极值: {max_neg:.6f}\n'
            f'平均值: {y_mean:.6f}\n'
            f'标准差(σ): {y_std:.6f}\n'
            f'数据点数: {len(y_seg)}'
        )
        self.stats_text.setText(stats)

        for i in range(self.curve_list.count()):
            item = self.curve_list.item(i)
            font = item.font()
            font.setBold(item.data(Qt.UserRole) == idx)
            item.setFont(font)

    def closeEvent(self, event):
        self._plotted_lines.clear()
        if hasattr(self, 'figure'):
            self.figure.clear()
            plt.close(self.figure)
        super().closeEvent(event)


class PlotView(QWidget):
    def __init__(self):
        super().__init__()
        self._data_tabs = []
        self.line_width = LINE_WIDTH_DEFAULT
        self.cursor_font_size = CURSOR_FONT_SIZE
        self.legend_font_size = LEGEND_FONT_SIZE
        self.y1_title = DEFAULT_Y1_TITLE
        self.y2_title = DEFAULT_Y2_TITLE
        self._image_counter = 0
        self._current_image_item = None
        self._suppress_autosave = False
        self._undo_stack = []
        self._sensor_name_map = {}

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        left_panel = QWidget()
        left_panel_layout = QHBoxLayout(left_panel)
        left_panel_layout.setContentsMargins(4, 4, 4, 4)
        left_panel_layout.setSpacing(6)

        tree_column = QWidget()
        tree_column.setMinimumWidth(180)
        tree_layout = QVBoxLayout(tree_column)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        tree_layout.setSpacing(4)

        tree_layout.addWidget(QLabel('传感器名称列表:'))
        self.sensor_search = QLineEdit()
        self.sensor_search.setPlaceholderText('搜索传感器...')
        self.sensor_search.setClearButtonEnabled(True)
        self.sensor_search.setStyleSheet('font-size: 8pt; padding: 2px 4px;')
        self.sensor_search.textChanged.connect(self._on_sensor_search)
        tree_layout.addWidget(self.sensor_search)
        self.sensor_tree = QTreeWidget()
        self.sensor_tree.setHeaderHidden(True)
        self.sensor_tree.setIndentation(0)
        self.sensor_tree.setSelectionMode(QAbstractItemView.SingleSelection)
        tree_layout.addWidget(self.sensor_tree)
        self.sensor_tree.itemDoubleClicked.connect(self._on_tree_double_click)
        left_panel_layout.addWidget(tree_column, 1)

        pool_column = QWidget()
        pool_column.setMinimumWidth(200)
        pool_column_layout = QVBoxLayout(pool_column)
        pool_column_layout.setContentsMargins(0, 0, 0, 0)
        pool_column_layout.setSpacing(4)

        pool_column_layout.addWidget(QLabel('图像列表:'))
        self.image_list = QListWidget()
        self.image_list.setMaximumHeight(120)
        self.image_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.image_list.customContextMenuRequested.connect(self._on_image_list_context_menu)
        self.image_list.currentItemChanged.connect(self._on_image_list_activated)
        pool_column_layout.addWidget(self.image_list)

        self.add_image_btn = QPushButton('创建新图像')
        self.add_image_btn.setMinimumHeight(22)
        self.add_image_btn.setStyleSheet('font-size: 8pt; padding: 2px 6px;')
        self.add_image_btn.clicked.connect(self._on_add_to_image_list)
        pool_column_layout.addWidget(self.add_image_btn)

        pool1_layout = QVBoxLayout()
        pool1_layout.setContentsMargins(0, 0, 0, 0)
        pool1_layout.setSpacing(4)
        pool1_header = QHBoxLayout()
        pool1_header.addWidget(QLabel('数据池1（双击添加/移除）:'))
        self.y1_edit = QLineEdit()
        self.y1_edit.setText(DEFAULT_Y1_TITLE)
        self.y1_edit.setMaximumWidth(80)
        self.y1_edit.setStyleSheet('font-size: 8pt; padding: 1px 2px;')
        self.y1_edit.setToolTip('Y轴标题')
        self.y1_edit.editingFinished.connect(lambda: self._on_title_changed(1))
        pool1_header.addWidget(self.y1_edit)
        pool1_header.addStretch()
        pool1_layout.addLayout(pool1_header)
        self.data_pool1 = QListWidget()
        self.data_pool1.setMaximumHeight(120)
        self.data_pool1.setContextMenuPolicy(Qt.CustomContextMenu)
        self.data_pool1.customContextMenuRequested.connect(
            lambda p: self._on_pool_context_menu(self.data_pool1, p))
        self.data_pool1.itemDoubleClicked.connect(
            lambda i: self._on_pool_double_click(i, self.data_pool1))
        pool1_layout.addWidget(self.data_pool1)
        pool_column_layout.addLayout(pool1_layout)

        arrows_widget = QWidget()
        arrows_layout = QHBoxLayout(arrows_widget)
        arrows_layout.setContentsMargins(0, 0, 0, 0)
        arrows_layout.setSpacing(2)
        btn_down = QPushButton('↓ 移到池2')
        btn_down.setMinimumHeight(24)
        btn_down.setStyleSheet('font-size: 8pt; padding: 2px 4px;')
        btn_down.clicked.connect(lambda: self._transfer_pool(self.data_pool1, self.data_pool2))
        arrows_layout.addWidget(btn_down)
        btn_up = QPushButton('↑ 移到池1')
        btn_up.setMinimumHeight(24)
        btn_up.setStyleSheet('font-size: 8pt; padding: 2px 4px;')
        btn_up.clicked.connect(lambda: self._transfer_pool(self.data_pool2, self.data_pool1))
        arrows_layout.addWidget(btn_up)
        pool_column_layout.addWidget(arrows_widget)

        pool2_layout = QVBoxLayout()
        pool2_layout.setContentsMargins(0, 0, 0, 0)
        pool2_layout.setSpacing(4)
        pool2_header = QHBoxLayout()
        pool2_header.addWidget(QLabel('数据池2（双击添加/移除）:'))
        self.y2_edit = QLineEdit()
        self.y2_edit.setText(DEFAULT_Y2_TITLE)
        self.y2_edit.setMaximumWidth(80)
        self.y2_edit.setStyleSheet('font-size: 8pt; padding: 1px 2px;')
        self.y2_edit.setToolTip('Y轴标题')
        self.y2_edit.editingFinished.connect(lambda: self._on_title_changed(2))
        pool2_header.addWidget(self.y2_edit)
        pool2_header.addStretch()
        pool2_layout.addLayout(pool2_header)
        self.data_pool2 = QListWidget()
        self.data_pool2.setMaximumHeight(120)
        self.data_pool2.setContextMenuPolicy(Qt.CustomContextMenu)
        self.data_pool2.customContextMenuRequested.connect(
            lambda p: self._on_pool_context_menu(self.data_pool2, p))
        self.data_pool2.itemDoubleClicked.connect(
            lambda i: self._on_pool_double_click(i, self.data_pool2))
        pool2_layout.addWidget(self.data_pool2)
        pool_column_layout.addLayout(pool2_layout)

        range_group = QGroupBox('坐标范围')
        range_layout = QFormLayout(range_group)
        self.auto_range_cb = QCheckBox('自动范围')
        self.auto_range_cb.setChecked(True)
        self.auto_range_cb.toggled.connect(self._on_auto_range_toggled)
        range_layout.addRow(self.auto_range_cb)
        self.x_min_edit = QLineEdit()
        self.x_max_edit = QLineEdit()
        self.y1_min_edit = QLineEdit()
        self.y1_max_edit = QLineEdit()
        self.y2_min_edit = QLineEdit()
        self.y2_max_edit = QLineEdit()
        for e in (self.x_min_edit, self.x_max_edit,
                  self.y1_min_edit, self.y1_max_edit,
                  self.y2_min_edit, self.y2_max_edit):
            e.setEnabled(False)
            e.setMaximumWidth(100)
            e.editingFinished.connect(self._on_range_changed)
        range_layout.addRow('X 最小值:', self.x_min_edit)
        range_layout.addRow('X 最大值:', self.x_max_edit)
        range_layout.addRow('Y1 最小值:', self.y1_min_edit)
        range_layout.addRow('Y1 最大值:', self.y1_max_edit)
        range_layout.addRow('Y2 最小值:', self.y2_min_edit)
        range_layout.addRow('Y2 最大值:', self.y2_max_edit)
        pool_column_layout.addWidget(range_group)

        pool_column.setSizePolicy(
            pool_column.sizePolicy().horizontalPolicy(),
            QSizePolicy.Fixed)

        left_panel_layout.addWidget(pool_column, 0, Qt.AlignTop)
        left_panel_layout.addStretch()

        self.figure = Figure(figsize=(10, 6))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)

        self.toolbar = PlotToolbar()
        self.toolbar.mode_changed.connect(self._on_toolbar_action)

        self._home_limits = None
        self._zoom_rect = None
        self._zoom_start = None
        self._cursor_floating = None
        self._cursor_annotations = []
        self._cursor_line_data = []

        self.canvas.mpl_connect('button_press_event', self._canvas_press)
        self.canvas.mpl_connect('motion_notify_event', self._canvas_motion)
        self.canvas.mpl_connect('button_release_event', self._canvas_release)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        layout.addWidget(splitter)

        self._bold_font = QFont()
        self._bold_font.setBold(True)

        self._create_default_canvas()

    def set_data_tabs(self, data_tabs):
        self._data_tabs = data_tabs

    def _create_default_canvas(self):
        item = QListWidgetItem('临时画布')
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        item.setData(Qt.UserRole, None)
        item.setData(DEFAULT_CANVAS_ROLE, True)
        self.image_list.insertItem(0, item)
        self.image_list.setCurrentItem(item)

    def _is_default_canvas(self, item):
        if item is None:
            return False
        return item.data(DEFAULT_CANVAS_ROLE) is True

    def _save_current_state(self):
        if self._suppress_autosave:
            return
        if self._current_image_item is None:
            return
        if self._is_default_canvas(self._current_image_item):
            return

        pool1_data = []
        for i in range(self.data_pool1.count()):
            pitem = self.data_pool1.item(i)
            data = pitem.data(Qt.UserRole)
            if data is not None:
                pool1_data.append((data, pitem.text()))

        pool2_data = []
        for i in range(self.data_pool2.count()):
            pitem = self.data_pool2.item(i)
            data = pitem.data(Qt.UserRole)
            if data is not None:
                pool2_data.append((data, pitem.text()))

        cursor_anns = self._save_annotations_data()

        state = {
            'pool1_data': pool1_data,
            'pool2_data': pool2_data,
            'y1_title': self.y1_title,
            'y2_title': self.y2_title,
            'cursor_annotations': cursor_anns,
            'auto_range': self.auto_range_cb.isChecked(),
            'x_min': self.x_min_edit.text(),
            'x_max': self.x_max_edit.text(),
            'y1_min': self.y1_min_edit.text(),
            'y1_max': self.y1_max_edit.text(),
            'y2_min': self.y2_min_edit.text(),
            'y2_max': self.y2_max_edit.text(),
        }

        if hasattr(self, 'ax') and self.ax is not None:
            state['xlim'] = self.ax.get_xlim()
            state['ylim'] = self.ax.get_ylim()
        if hasattr(self, 'ax2') and self.ax2 is not None:
            state['ax2_ylim'] = self.ax2.get_ylim()
        if self._home_limits is not None:
            state['home_limits'] = self._home_limits

        self._current_image_item.setData(Qt.UserRole, state)

    def _push_undo(self):
        if self._current_image_item is None:
            return
        if self._is_default_canvas(self._current_image_item):
            return
        images = []
        current_idx = -1
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            name = item.text()
            state = item.data(Qt.UserRole)
            if state is not None:
                state = state.copy()
            images.append((name, state))
            if item is self._current_image_item:
                current_idx = i
        self._undo_stack.append({'current_image_index': current_idx, 'images': images})
        if len(self._undo_stack) > MAX_UNDO_STEPS:
            self._undo_stack.pop(0)

    def _undo(self):
        if not self._undo_stack:
            return
        entry = self._undo_stack.pop()
        self._suppress_autosave = True
        try:
            self.image_list.blockSignals(True)
            self.image_list.clear()
            current_idx = entry['current_image_index']
            for i, (name, state) in enumerate(entry['images']):
                item = QListWidgetItem(name)
                item.setData(Qt.UserRole, state)
                self.image_list.addItem(item)
            self.image_list.blockSignals(False)
            if 0 <= current_idx < self.image_list.count():
                target_item = self.image_list.item(current_idx)
                self._current_image_item = target_item
                self.image_list.setCurrentItem(target_item)
            elif self.image_list.count() > 0:
                target_item = self.image_list.item(0)
                self._current_image_item = target_item
                self.image_list.setCurrentItem(target_item)
        finally:
            self._suppress_autosave = False

    def keyPressEvent(self, event):
        modifiers = event.modifiers()
        if modifiers == Qt.ControlModifier and event.key() == Qt.Key_Z:
            self._undo()
        else:
            super().keyPressEvent(event)

    def _restore_state(self, item):
        if self._is_default_canvas(item):
            self._clear_plot()
            return

        state = item.data(Qt.UserRole)
        if state is None:
            self._clear_plot()
            return

        self._suppress_autosave = True

        pool1_data = state.get('pool1_data', [])
        pool2_data = state.get('pool2_data', [])

        self.data_pool1.clear()
        for data, display_text in pool1_data:
            self.data_pool1.addItem(self._create_pool_item(data, display_text))

        self.data_pool2.clear()
        for data, display_text in pool2_data:
            self.data_pool2.addItem(self._create_pool_item(data, display_text))

        self.y1_title = state.get('y1_title', DEFAULT_Y1_TITLE)
        self.y1_edit.setText(self.y1_title)
        self.y2_title = state.get('y2_title', DEFAULT_Y2_TITLE)
        self.y2_edit.setText(self.y2_title)

        self.auto_range_cb.setChecked(state.get('auto_range', True))
        self.x_min_edit.setText(state.get('x_min', ''))
        self.x_max_edit.setText(state.get('x_max', ''))
        self.y1_min_edit.setText(state.get('y1_min', ''))
        self.y1_max_edit.setText(state.get('y1_max', ''))
        self.y2_min_edit.setText(state.get('y2_min', ''))
        self.y2_max_edit.setText(state.get('y2_max', ''))

        self._cursor_annotations = []
        if self.data_pool1.count() == 0 and self.data_pool2.count() == 0:
            self.figure.clear()
            self.ax = self.figure.add_subplot(111)
            self.ax2 = None
            self._show_empty_plot_message()
            self.canvas.draw()
            self._home_limits = None
        else:
            self._on_plot()

        self.refresh_sensor_list()

        self._restore_annotations_data(state.get('cursor_annotations', []))

        xlim = state.get('xlim')
        ylim = state.get('ylim')
        if xlim is not None and ylim is not None:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        ax2_ylim = state.get('ax2_ylim')
        if ax2_ylim is not None and hasattr(self, 'ax2') and self.ax2 is not None:
            self.ax2.set_ylim(ax2_ylim)

        self.canvas.draw()

        ax2_ylim = self._get_ax2_ylim_safe()
        self._home_limits = state.get('home_limits', (self.ax.get_xlim(), self.ax.get_ylim(), ax2_ylim))

        self._suppress_autosave = False
        self._save_current_state()

    def _clear_plot(self):
        self._suppress_autosave = True
        self.data_pool1.clear()
        self.data_pool2.clear()
        self.y1_title = DEFAULT_Y1_TITLE
        self.y1_edit.setText(DEFAULT_Y1_TITLE)
        self.y2_title = DEFAULT_Y2_TITLE
        self.y2_edit.setText(DEFAULT_Y2_TITLE)
        self.auto_range_cb.setChecked(True)
        self.x_min_edit.clear()
        self.x_max_edit.clear()
        self.y1_min_edit.clear()
        self.y1_max_edit.clear()
        self.y2_min_edit.clear()
        self.y2_max_edit.clear()
        self._zoom_rect = None
        self._zoom_start = None
        self._cursor_floating = None
        self._cursor_annotations = []
        self._cursor_line_data = []
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.ax2 = None
        self._show_empty_plot_message()
        self.canvas.draw()
        self._home_limits = None
        self.refresh_sensor_list()
        self._suppress_autosave = False

    def _on_sensor_search(self, text):
        text = text.strip().lower()
        for i in range(self.sensor_tree.topLevelItemCount()):
            file_item = self.sensor_tree.topLevelItem(i)
            file_match = text in file_item.text(0).lower()
            any_child_match = False
            for j in range(file_item.childCount()):
                child = file_item.child(j)
                child_match = text == '' or text in child.text(0).lower()
                child.setHidden(not child_match)
                if child_match:
                    any_child_match = True
            file_item.setHidden(not (file_match or any_child_match or text == ''))
            if any_child_match and text != '':
                file_item.setExpanded(True)

    def refresh_sensor_list(self):
        for pool in (self.data_pool1, self.data_pool2):
            for i in range(pool.count() - 1, -1, -1):
                item = pool.item(i)
                data = item.data(Qt.UserRole)
                flag = data[3] if len(data) > 3 else None
                if data is not None and flag != 'error' and data[1] is not None and data[1] not in self._data_tabs:
                    pool.takeItem(i)

        existing_files = {}
        for i in range(self.sensor_tree.topLevelItemCount()):
            item = self.sensor_tree.topLevelItem(i)
            existing_files[item.text(0)] = item

        pool_selections = set()
        for pool in (self.data_pool1, self.data_pool2):
            for i in range(pool.count()):
                data = pool.item(i).data(Qt.UserRole)
                if data is not None:
                    pool_selections.add((data[0], data[2]))

        self._sensor_name_map.clear()

        bold_font = self._bold_font
        file_bg = QColor('#dce8f5')
        highlight_color = QColor('#0066cc')

        active_files = set()
        for tab in self._data_tabs:
            if tab.df is None:
                continue
            active_files.add(tab.filename)

            if tab.filename in existing_files:
                file_item = existing_files[tab.filename]
                while file_item.childCount() > 0:
                    file_item.removeChild(file_item.child(0))
            else:
                file_item = QTreeWidgetItem([tab.filename])
                file_item.setFlags(file_item.flags() & ~Qt.ItemIsSelectable)
                file_item.setFont(0, bold_font)
                file_item.setBackground(0, file_bg)
                file_item.setExpanded(True)
                self.sensor_tree.addTopLevelItem(file_item)

            for col in tab.df.columns:
                name = _get_display_name(col)
                if '时间' in name or 'time' in name.lower():
                    continue
                code = _get_code_name(col)
                display_label = f'{name} ({code})' if code else name
                child = QTreeWidgetItem([display_label])
                self._sensor_name_map[(tab.filename, display_label)] = name

                match_color = None
                if tab.filename == '自定义':
                    for fi in tab._formula_item_error:
                        if fi < len(tab.formulas) and tab.formulas[fi].result_name == name:
                            match_color = QColor('#cc0000')
                            break
                    if match_color is None:
                        for fi in tab._formula_item_fuzzy:
                            if fi < len(tab.formulas) and tab.formulas[fi].result_name == name:
                                match_color = QColor('#2e7d32')
                                break

                if match_color is not None:
                    child.setForeground(0, match_color)
                elif (tab.filename, name) in pool_selections:
                    child.setForeground(0, highlight_color)
                    child_font = QFont()
                    child_font.setBold(True)
                    child.setFont(0, child_font)
                file_item.addChild(child)

        for filename in list(existing_files.keys()):
            if filename not in active_files:
                idx = self.sensor_tree.indexOfTopLevelItem(existing_files[filename])
                if idx >= 0:
                    self.sensor_tree.takeTopLevelItem(idx)

        self._on_sensor_search(self.sensor_search.text())

    def _on_auto_range_toggled(self, checked):
        for e in (self.x_min_edit, self.x_max_edit,
                  self.y1_min_edit, self.y1_max_edit,
                  self.y2_min_edit, self.y2_max_edit):
            e.setEnabled(not checked)
        if checked:
            self.ax.set_autoscale_on(True)
            self.ax.autoscale_view()
            if self.ax2 is not None:
                self.ax2.set_autoscale_on(True)
                self.ax2.autoscale_view()
            self.canvas.draw()
            ax2_ylim = self._get_ax2_ylim_safe()
            self._home_limits = (self.ax.get_xlim(), self.ax.get_ylim(), ax2_ylim)
        self._save_current_state()

    def _on_range_changed(self):
        if self.auto_range_cb.isChecked():
            self._save_current_state()
            return
        has_pool2 = hasattr(self, 'ax2') and self.ax2 is not None
        self._set_range_from_edits(has_pool2)
        self.canvas.draw_idle()
        ax2_ylim = self._get_ax2_ylim_safe()
        self._home_limits = (self.ax.get_xlim(), self.ax.get_ylim(), ax2_ylim)
        self._save_current_state()

    def _on_title_changed(self, pool_id):
        self._push_undo()
        if pool_id == 1:
            self.y1_title = self.y1_edit.text().strip() or DEFAULT_Y1_TITLE
        else:
            self.y2_title = self.y2_edit.text().strip() or DEFAULT_Y2_TITLE
        if self.data_pool1.count() > 0 or self.data_pool2.count() > 0:
            self._on_plot()
        self._save_current_state()

    def _on_tree_double_click(self, item):
        if item.parent() is None:
            return
        self._push_undo()
        parent = item.parent()
        filename = parent.text(0)
        sensor_name = self._sensor_name_map.get(
            (filename, item.text(0)), item.text(0))

        for pool in (self.data_pool1, self.data_pool2):
            for i in range(pool.count()):
                pool_item = pool.item(i)
                data = pool_item.data(Qt.UserRole)
                if data is not None and data[0] == filename and data[2] == sensor_name:
                    self._remove_from_pool(pool_item, pool)
                    return

        tab = self._find_tab_by_filename(filename)
        pool_item = QListWidgetItem(f'{filename[:20]}: {sensor_name}')
        pool_item.setData(Qt.UserRole, (filename, tab, sensor_name, None))
        self.data_pool1.addItem(pool_item)
        item.setForeground(0, QColor('#0066cc'))
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        self._on_plot()
        self._save_current_state()

    def _on_pool_double_click(self, pool_item, pool):
        self._push_undo()
        self._remove_from_pool(pool_item, pool)

    def _remove_from_pool(self, pool_item, pool):
        data = pool_item.data(Qt.UserRole)
        if data is None:
            return
        filename, tab, sensor_name = data[0], data[1], data[2]
        row = pool.row(pool_item)
        pool.takeItem(row)

        for i in range(self.sensor_tree.topLevelItemCount()):
            file_item = self.sensor_tree.topLevelItem(i)
            if file_item.text(0) != filename:
                continue
            for j in range(file_item.childCount()):
                child = file_item.child(j)
                mapped_name = self._sensor_name_map.get(
                    (filename, child.text(0)), child.text(0))
                if mapped_name == sensor_name:
                    child.setForeground(0, QColor('#000000'))
                    font = child.font(0)
                    font.setBold(False)
                    child.setFont(0, font)
                    self._on_plot()
                    self._save_current_state()
                    return

    def _transfer_pool(self, from_pool, to_pool):
        item = from_pool.currentItem()
        if item is None:
            return
        self._push_undo()
        data = item.data(Qt.UserRole)
        if data is None:
            return
        for i in range(to_pool.count()):
            existing = to_pool.item(i)
            existing_data = existing.data(Qt.UserRole)
            if existing_data is not None and existing_data[0] == data[0] and existing_data[2] == data[2]:
                return
        row = from_pool.row(item)
        from_pool.takeItem(row)
        to_pool.addItem(item)
        self._on_plot()
        self._save_current_state()

    def _on_pool_context_menu(self, pool, pos):
        item = pool.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        row = pool.row(item)
        if row > 0:
            move_up_action = menu.addAction('上移')
        else:
            move_up_action = None
        if row < pool.count() - 1:
            move_down_action = menu.addAction('下移')
        else:
            move_down_action = None
        menu.addSeparator()
        rename_action = menu.addAction('重命名')
        action = menu.exec_(pool.mapToGlobal(pos))
        if move_up_action is not None and action == move_up_action:
            self._move_pool_item(pool, row, row - 1)
        elif move_down_action is not None and action == move_down_action:
            self._move_pool_item(pool, row, row + 1)
        elif action == rename_action:
            self._push_undo()
            data = item.data(Qt.UserRole)
            if data is None:
                return
            parts = item.text().split(': ', 1)
            current_name = parts[1] if len(parts) > 1 else item.text()
            new_name, ok = QInputDialog.getText(
                self, '重命名', '请输入新名称:', text=current_name)
            if ok and new_name.strip():
                filename = data[0]
                item.setText(f'{filename[:20]}: {new_name.strip()}')
                self._on_plot()
                self._save_current_state()

    def _move_pool_item(self, pool, from_row, to_row):
        self._push_undo()
        item = pool.takeItem(from_row)
        pool.insertItem(to_row, item)
        pool.setCurrentItem(item)
        self._on_plot()
        self._save_current_state()

    def _move_image_list_item(self, from_row, to_row):
        item = self.image_list.takeItem(from_row)
        self.image_list.insertItem(to_row, item)
        self.image_list.setCurrentItem(item)

    def _find_tab_by_filename(self, filename):
        for tab in self._data_tabs:
            if tab.filename == filename:
                return tab
        return None

    def _on_add_to_image_list(self):
        self._push_undo()
        self._image_counter += 1
        name = f'图像 {self._image_counter}'

        empty_state = {
            'pool1_data': [],
            'pool2_data': [],
            'y1_title': DEFAULT_Y1_TITLE,
            'y2_title': DEFAULT_Y2_TITLE,
            'cursor_annotations': [],
            'auto_range': True,
            'x_min': '', 'x_max': '',
            'y1_min': '', 'y1_max': '',
            'y2_min': '', 'y2_max': '',
        }

        image_item = QListWidgetItem(name)
        image_item.setData(Qt.UserRole, empty_state)
        self.image_list.addItem(image_item)
        self.image_list.setCurrentItem(image_item)

    def _on_image_list_activated(self, current, previous):
        if current is None:
            return
        if previous is not None and previous is not current:
            if not self._is_default_canvas(previous):
                prev_item = self._current_image_item
                self._current_image_item = previous
                self._save_current_state()
                self._current_image_item = prev_item
        self._current_image_item = current
        self._undo_stack.clear()
        self._restore_state(current)

    def _on_image_list_context_menu(self, pos):
        item = self.image_list.itemAt(pos)
        if item is None:
            return
        is_default = self._is_default_canvas(item)
        menu = QMenu(self)
        row = self.image_list.row(item)
        if row > 0:
            move_up_action = menu.addAction('上移')
        else:
            move_up_action = None
        if row < self.image_list.count() - 1:
            move_down_action = menu.addAction('下移')
        else:
            move_down_action = None
        menu.addSeparator()
        rename_action = None
        if not is_default:
            rename_action = menu.addAction('重命名')
        delete_action = menu.addAction('临时画布不可删除' if is_default else '删除')
        if is_default:
            delete_action.setEnabled(False)
        action = menu.exec_(self.image_list.mapToGlobal(pos))
        if action is not None:
            self._push_undo()
        if move_up_action is not None and action == move_up_action:
            self._move_image_list_item(row, row - 1)
        elif move_down_action is not None and action == move_down_action:
            self._move_image_list_item(row, row + 1)
        elif rename_action is not None and action == rename_action:
            new_name, ok = QInputDialog.getText(
                self, '重命名', '请输入新名称:', text=item.text())
            if ok and new_name.strip():
                item.setText(new_name.strip())
        elif action == delete_action and not is_default:
            row = self.image_list.row(item)
            self.image_list.takeItem(row)

    def build_images_data(self):
        images_data = []
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if self._is_default_canvas(item):
                continue

            state = item.data(Qt.UserRole)
            if state is None:
                continue

            image_name = item.text()
            y1_title = state.get('y1_title', DEFAULT_Y1_TITLE)
            y2_title = state.get('y2_title', DEFAULT_Y2_TITLE)

            pool1 = []
            for data, display_text in state.get('pool1_data', []):
                sensor_name = data[2]
                filename = data[0]
                parts = display_text.split(': ', 1)
                renamed_name = parts[1] if len(parts) > 1 else sensor_name
                pool1.append({
                    'original_name': sensor_name,
                    'renamed_name': renamed_name,
                    'filename': filename
                })

            pool2 = []
            for data, display_text in state.get('pool2_data', []):
                sensor_name = data[2]
                filename = data[0]
                parts = display_text.split(': ', 1)
                renamed_name = parts[1] if len(parts) > 1 else sensor_name
                pool2.append({
                    'original_name': sensor_name,
                    'renamed_name': renamed_name,
                    'filename': filename
                })

            images_data.append({
                'name': image_name,
                'y1_title': y1_title,
                'y2_title': y2_title,
                'pool1': pool1,
                'pool2': pool2
            })
        return images_data

    def export_images(self):
        images_data = self.build_images_data()
        export_obj = {
            'version': 3,
            'images': images_data
        }
        path, _ = QFileDialog.getSaveFileName(
            self, '导出图像配置', '', 'JSON (*.json)')
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(export_obj, f, ensure_ascii=False, indent=2)

    def process_images_import(self, images_data):

        name_to_tabs = {}
        for tab in self._data_tabs:
            if tab.df is None:
                continue
            for col in tab.df.columns:
                name = _get_display_name(col)
                if '时间' in name or 'time' in name.lower():
                    continue
                name_to_tabs.setdefault(name, []).append(tab)

        any_has_error = False
        any_has_fuzzy = False

        for image_data in images_data:
            image_name = image_data.get('name', '未命名')
            y1_title = image_data.get('y1_title', DEFAULT_Y1_TITLE)
            y2_title = image_data.get('y2_title', DEFAULT_Y2_TITLE)

            has_error = False
            has_fuzzy = False

            def _build_pool_data(sensor_list):
                nonlocal has_error, has_fuzzy
                pool_data = []
                seen_keys = set()
                for sensor_info in sensor_list:
                    original_name = sensor_info.get('original_name', '')
                    renamed_name = sensor_info.get('renamed_name', original_name)
                    saved_filename = sensor_info.get('filename', '')

                    tabs = name_to_tabs.get(original_name, [])
                    error = False
                    fuzzy = False

                    if not tabs:
                        error = True
                        tab = None
                        filename = ''
                    elif len(tabs) == 1:
                        tab = tabs[0]
                        filename = tab.filename
                    else:
                        best_tab = None
                        best_score = 0.0
                        for candidate in tabs:
                            score = SequenceMatcher(
                                None, saved_filename.lower(),
                                candidate.filename.lower()).ratio()
                            if score > best_score:
                                best_score = score
                                best_tab = candidate
                        if best_score >= FUZZY_MATCH_THRESHOLD:
                            tab = best_tab
                            filename = tab.filename
                            fuzzy = True
                        else:
                            error = True
                            tab = None
                            filename = ''

                    if (saved_filename, original_name) in seen_keys:
                        error = True
                    seen_keys.add((saved_filename, original_name))

                    if error:
                        has_error = True
                        display_text = f'[缺失] {renamed_name}'
                        pool_data.append((('', None, original_name, 'error'), display_text))
                    elif fuzzy:
                        has_fuzzy = True
                        display_text = f'{filename[:20]}: {renamed_name}'
                        pool_data.append(((filename, tab, original_name, 'fuzzy'), display_text))
                    else:
                        display_text = f'{filename[:20]}: {renamed_name}'
                        pool_data.append(((filename, tab, original_name, None), display_text))
                return pool_data

            pool1_data = _build_pool_data(image_data.get('pool1', []))
            pool2_data = _build_pool_data(image_data.get('pool2', []))

            self._image_counter += 1

            state = {
                'pool1_data': pool1_data,
                'pool2_data': pool2_data,
                'y1_title': y1_title,
                'y2_title': y2_title,
                'cursor_annotations': [],
                'auto_range': True,
                'x_min': '', 'x_max': '',
                'y1_min': '', 'y1_max': '',
                'y2_min': '', 'y2_max': '',
            }

            image_item = QListWidgetItem(image_name)
            if has_error:
                image_item.setForeground(Qt.red)
                any_has_error = True
            elif has_fuzzy:
                image_item.setForeground(QColor('#2e7d32'))
                any_has_fuzzy = True
            image_item.setData(Qt.UserRole, state)
            self.image_list.addItem(image_item)
            self.image_list.setCurrentItem(image_item)

        return any_has_error, any_has_fuzzy

    def import_images(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '导入图像配置', '', 'JSON (*.json)')
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                import_obj = json.load(f)
        except Exception:
            return
        self.process_images_import(import_obj.get('images', []))

    def export_origin_txt(self):
        all_items = []
        for pool in (self.data_pool1, self.data_pool2):
            for i in range(pool.count()):
                pool_item = pool.item(i)
                data = pool_item.data(Qt.UserRole)
                if data is None:
                    continue
                flag = data[3] if len(data) > 3 else None
                if flag == 'error':
                    continue
                filename, tab, sensor_name = data[0], data[1], data[2]
                if tab is None or tab.df is None:
                    continue
                col = _find_column_by_display_name(tab.df, sensor_name)
                if col is None:
                    continue
                time_col = _find_time_column(tab.df)
                if time_col is None:
                    continue
                all_items.append((pool_item, data, col, time_col))

        if not all_items:
            return

        ref_data = all_items[0][1]
        ref_tab = ref_data[1]
        ref_time_col = all_items[0][3]
        ref_time = ref_tab.df[ref_time_col].values.astype(float)

        name_counts = {}
        for _, data, _, _ in all_items:
            name = data[2]
            name_counts[name] = name_counts.get(name, 0) + 1

        columns = {}
        column_names = []

        for pool_item, data, col, time_col in all_items:
            filename, tab, sensor_name = data[0], data[1], data[2]

            if name_counts.get(sensor_name, 0) > 1:
                col_name = f'{sensor_name}_{filename}'
            else:
                col_name = sensor_name

            item_time = tab.df[time_col].values.astype(float)
            item_values = tab.df[col].values.astype(float)

            if len(ref_time) == len(item_time) and np.allclose(ref_time, item_time):
                interp_values = item_values
            else:
                interp_values = np.interp(ref_time, item_time, item_values)

            column_names.append(col_name)
            columns[col_name] = interp_values

        path, _ = QFileDialog.getSaveFileName(
            self, '导出为Origin格式', '', 'TXT (*.txt)')
        if not path:
            return

        with open(path, 'w', encoding='utf-8') as f:
            header = 'Time\t' + '\t'.join(column_names)
            f.write(header + '\n')
            for i in range(len(ref_time)):
                row = [f'{ref_time[i]:.6f}']
                for name in column_names:
                    row.append(f'{columns[name][i]:.6f}')
                f.write('\t'.join(row) + '\n')

    def export_all_images(self):
        items = []
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if self._is_default_canvas(item):
                continue
            state = item.data(Qt.UserRole)
            if not state:
                continue
            if not state.get('pool1_data') and not state.get('pool2_data'):
                continue
            items.append(item)

        if not items:
            QMessageBox.information(self, '导出图片', '没有可导出的画布。')
            return

        directory = QFileDialog.getExistingDirectory(self, '选择图片保存目录')
        if not directory:
            return

        current_item = self._current_image_item
        for item in items:
            self.image_list.setCurrentItem(item)
            name = item.text().strip() or '图像'
            safe_name = self._safe_filename(name)
            self._save_current_figure(os.path.join(directory, f'{safe_name}.png'))

        if current_item is not None:
            self.image_list.setCurrentItem(current_item)

        QMessageBox.information(self, '导出图片',
                                f'已导出 {len(items)} 张图片到：\n{directory}')

    def _save_current_figure(self, path):
        self.figure.savefig(path, dpi=150, bbox_inches='tight')

    def _safe_filename(self, name):
        invalid_chars = '<>:"/\\|?*'
        result = ''.join(
            ch if ch not in invalid_chars and ord(ch) >= 32 else '_'
            for ch in name
        )
        result = result.strip().rstrip('.')
        return result or '图像'

    def _on_plot(self):
        if self.data_pool1.count() == 0 and self.data_pool2.count() == 0:
            return

        saved_annotations = self._save_annotations_data()

        self._zoom_rect = None
        self._zoom_start = None
        self._cursor_floating = None
        self._cursor_annotations = []
        self._cursor_line_data = []
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)

        has_pool2 = self.data_pool2.count() > 0
        if has_pool2:
            self.ax2 = self.ax.twinx()
        else:
            self.ax2 = None

        plotted1 = self._plot_pool(self.ax, self.data_pool1, COLORS_POOL1, self.y1_title)
        plotted2 = self._plot_pool(self.ax2, self.data_pool2, COLORS_POOL2, self.y2_title) if has_pool2 else False

        if plotted1 or plotted2:
            self.ax.set_xlabel('时间')
            self.ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            self.ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
            self.ax.grid(True, which='major', alpha=0.35, color='#888888')
            self.ax.grid(True, which='minor', alpha=0.15, color='#bbbbbb', linestyle=':')
            self.ax.tick_params(which='both', direction='in')
            self.ax.tick_params(which='minor', length=3, color='#888888')
            self.ax.tick_params(which='major', length=6)

            if has_pool2 and plotted2:
                self.ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
                self.ax2.tick_params(which='both', direction='in')
                self.ax2.tick_params(which='minor', length=3, color='#888888')
                self.ax2.tick_params(which='major', length=6)

            lines1, labels1 = self.ax.get_legend_handles_labels()
            if has_pool2 and plotted2:
                lines2, labels2 = self.ax2.get_legend_handles_labels()
                self.ax.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=self.legend_font_size)
            else:
                self.ax.legend(lines1, labels1, loc='best', fontsize=self.legend_font_size)

            self._cursor_line_data = []
            for line in self.ax.get_lines():
                label = line.get_label()
                if label and not label.startswith('_'):
                    self._cursor_line_data.append(
                        (line.get_xdata(), line.get_ydata(), label,
                         line.get_color(), self.ax))
            if has_pool2 and self.ax2 is not None:
                for line in self.ax2.get_lines():
                    label = line.get_label()
                    if label and not label.startswith('_'):
                        self._cursor_line_data.append(
                            (line.get_xdata(), line.get_ydata(), label,
                             line.get_color(), self.ax2))

            if not self.auto_range_cb.isChecked():
                self._set_range_from_edits(has_pool2 and self.ax2 is not None)
        else:
            self._show_empty_plot_message()

        self._restore_annotations_data(saved_annotations)

        self.canvas.draw()
        ax2_ylim = self._get_ax2_ylim_safe() if has_pool2 else None
        self._home_limits = (self.ax.get_xlim(), self.ax.get_ylim(), ax2_ylim)
        self._save_current_state()

    def _plot_pool(self, ax, pool, colors, ylabel):
        plotted = False
        for i in range(pool.count()):
            pool_item = pool.item(i)
            data = pool_item.data(Qt.UserRole)
            if data is None:
                continue
            filename, tab, sensor_name = data[0], data[1], data[2]
            if tab is None or tab.df is None:
                continue

            df = tab.df
            time_col = _find_time_column(df)
            sensor_col = _find_column_by_display_name(df, sensor_name)

            if time_col is None or sensor_col is None:
                continue

            x = df[time_col].to_numpy(dtype=float)
            y = df[sensor_col].to_numpy(dtype=float)

            mask = ~(np.isnan(x) | np.isnan(y))
            x, y = x[mask], y[mask]

            if len(x) == 0:
                continue

            label = pool_item.text().split(': ', 1)[-1]
            color = colors[i % len(colors)]
            ax.plot(x, y, label=label, linewidth=self.line_width, color=color)
            plotted = True

        if plotted:
            ax.set_ylabel(ylabel, color='#555555')
            ax.tick_params(axis='y', colors='#555555')
        return plotted

    def _cleanup_tool_state(self):
        self._zoom_start = None
        if self._zoom_rect is not None:
            self._zoom_rect.remove()
            self._zoom_rect = None
        if self._cursor_floating is not None:
            self._cursor_floating.set_visible(False)

    def _on_toolbar_action(self, action):
        if action == 'home':
            if self._home_limits:
                self.ax.set_xlim(self._home_limits[0])
                self.ax.set_ylim(self._home_limits[1])
                if len(self._home_limits) > 2 and self._home_limits[2] is not None \
                        and hasattr(self, 'ax2') and self.ax2 is not None:
                    self.ax2.set_ylim(self._home_limits[2])
                self.canvas.draw()
                self._save_current_state()
        elif action == 'save':
            path, _ = QFileDialog.getSaveFileName(
                self, '保存图片', '', 'PNG (*.png);;JPG (*.jpg);;SVG (*.svg)')
            if path:
                self._save_current_figure(path)
        elif action in (PlotToolbar.MODE_ZOOM, PlotToolbar.MODE_FLUCTUATION, PlotToolbar.MODE_CURSOR):
            self._cleanup_tool_state()
            self.canvas.setCursor(Qt.CrossCursor)
            if action == PlotToolbar.MODE_CURSOR and self._cursor_floating is not None:
                self._cursor_floating.set_visible(True)
                self.canvas.draw_idle()
        else:
            self._cleanup_tool_state()
            self.canvas.setCursor(Qt.ArrowCursor)
            if self._cursor_floating is not None:
                self._cursor_floating.set_visible(False)
            self.canvas.draw_idle()

    def _canvas_press(self, event):
        if event.inaxes not in (self.ax, getattr(self, 'ax2', None)):
            return
        if event.button == 3 and self._remove_cursor_annotation(event):
            return
        mode = self.toolbar._current_mode
        self._zoom_start = None
        if mode == PlotToolbar.MODE_ZOOM:
            x, y = self._to_ax_coords(event)
            self._zoom_start = (x, y)
        elif mode == PlotToolbar.MODE_FLUCTUATION:
            x, y = self._to_ax_coords(event)
            self._zoom_start = (x, y)
        elif mode == PlotToolbar.MODE_CURSOR:
            if event.button == 1:
                self._pin_cursor_annotation(event)

    def _to_ax_coords(self, event):
        if event.inaxes is self.ax or event.xdata is None:
            return event.xdata, event.ydata
        ax2 = getattr(self, 'ax2', None)
        if ax2 is not None and event.inaxes is ax2:
            _, y_disp = ax2.transData.transform((event.xdata, event.ydata))
            _, y_ax = self.ax.transData.inverted().transform((event.xdata, y_disp))
            return event.xdata, y_ax
        return event.xdata, event.ydata

    def _draw_zoom_rect(self, event, color):
        x0, y0 = self._zoom_start
        x1, y1 = self._to_ax_coords(event)
        if x1 is None or y1 is None:
            return
        if self._zoom_rect is None:
            self._zoom_rect = Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                fill=False, edgecolor=color, linewidth=1, linestyle='--')
            self.ax.add_patch(self._zoom_rect)
        else:
            self._zoom_rect.set_bounds(
                min(x0, x1), min(y0, y1),
                abs(x1 - x0), abs(y1 - y0))
        self.canvas.draw_idle()

    def _canvas_motion(self, event):
        if event.inaxes not in (self.ax, getattr(self, 'ax2', None)):
            if (self.toolbar._current_mode == PlotToolbar.MODE_CURSOR
                    and self._cursor_floating is not None):
                self._cursor_floating.set_visible(False)
                self.canvas.draw_idle()
            return
        mode = self.toolbar._current_mode
        if mode == PlotToolbar.MODE_ZOOM and self._zoom_start is not None:
            self._draw_zoom_rect(event, 'red')
        elif mode == PlotToolbar.MODE_FLUCTUATION and self._zoom_start is not None:
            self._draw_zoom_rect(event, 'blue')
        elif mode == PlotToolbar.MODE_CURSOR:
            self._update_cursor_annotation(event)

    def _canvas_release(self, event):
        mode = self.toolbar._current_mode
        if mode == PlotToolbar.MODE_ZOOM and self._zoom_start is not None:
            x0, y0 = self._zoom_start
            x1, y1 = self._to_ax_coords(event)
            self._finish_drag_cleanup()
            if x1 is not None and y1 is not None and abs(x1 - x0) > 1e-9:
                self._push_undo()
                self.ax.set_xlim(min(x0, x1), max(x0, x1))
                self.ax.set_ylim(min(y0, y1), max(y0, y1))
                self.canvas.draw()
                self._save_current_state()
        elif mode == PlotToolbar.MODE_FLUCTUATION and self._zoom_start is not None:
            x0, y0 = self._zoom_start
            x1, y1 = self._to_ax_coords(event)
            self._finish_drag_cleanup()
            self.canvas.draw_idle()
            if x1 is not None and y1 is not None and abs(x1 - x0) > 1e-9:
                self._open_fluctuation_dialog(min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
        else:
            self._zoom_start = None
            self._save_current_state()

    def _finish_drag_cleanup(self):
        self._zoom_start = None
        if self._zoom_rect is not None:
            self._zoom_rect.remove()
            self._zoom_rect = None
        self.toolbar.reset_buttons()
        self.canvas.setCursor(Qt.ArrowCursor)
        self.canvas.draw_idle()

    def _open_fluctuation_dialog(self, x0, x1, y0, y1):
        curves_data = []
        y_range_ax2 = None
        for x_data, y_data, label, color, ax in self._cursor_line_data:
            mask = (x_data >= x0) & (x_data <= x1)
            y_in_range = y_data[mask]
            if len(y_in_range) == 0:
                continue

            if ax is not self.ax:
                y0_disp = self.ax.transData.transform([(0, y0)])[0, 1]
                y0_ax2 = ax.transData.inverted().transform([(0, y0_disp)])[0, 1]
                y1_disp = self.ax.transData.transform([(0, y1)])[0, 1]
                y1_ax2 = ax.transData.inverted().transform([(0, y1_disp)])[0, 1]
                y_check_low, y_check_high = min(y0_ax2, y1_ax2), max(y0_ax2, y1_ax2)
                if y_range_ax2 is None:
                    y_range_ax2 = (y_check_low, y_check_high)
            else:
                y_check_low, y_check_high = y0, y1

            if np.min(y_in_range) > y_check_high or np.max(y_in_range) < y_check_low:
                continue
            curves_data.append((x_data, y_data, label, color, 'ax1' if ax is self.ax else 'ax2'))

        if not curves_data:
            return

        dialog = FluctuationDialog((x0, x1), (y0, y1), curves_data, self, y_range_ax2)
        dialog.exec_()

    def _update_cursor_annotation(self, event):
        if event.inaxes not in (self.ax, getattr(self, 'ax2', None)):
            return
        if event.xdata is None or event.ydata is None:
            return

        best_result = self._find_nearest_point(event)

        if best_result is None:
            if self._cursor_floating is not None:
                self._cursor_floating.set_visible(False)
                self.canvas.draw_idle()
            return

        x, y, label, color, ax = best_result
        text = f'{label}\n({x:.4f}, {y:.4f})'
        if self._cursor_floating is None or self._cursor_floating.axes is not ax:
            if self._cursor_floating is not None:
                self._cursor_floating.remove()
            self._cursor_floating = ax.annotate(
                text, xy=(x, y), xytext=(15, 15),
                textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.9,
                          ec=color),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
                fontsize=self.cursor_font_size, color='black', zorder=100)
        else:
            self._cursor_floating.set_visible(True)
            self._cursor_floating.xy = (x, y)
            self._cursor_floating.set_text(text)
            self._cursor_floating.arrow_patch.set_color(color)
            self._cursor_floating.get_bbox_patch().set_edgecolor(color)
            self._cursor_floating.set_fontsize(self.cursor_font_size)

        self.canvas.draw_idle()

    def _pin_cursor_annotation(self, event):
        result = self._find_nearest_point(event)
        if result is None:
            return
        x, y, label, color, ax = result
        text = f'{label}\n({x:.4f}, {y:.4f})'
        ann = ax.annotate(
            text, xy=(x, y), xytext=(15, 15),
            textcoords='offset points',
            bbox=dict(boxstyle='round,pad=0.3', fc='#ffffcc', alpha=0.9,
                      ec=color),
            arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
            fontsize=self.cursor_font_size, color='black', zorder=100)
        ann.draggable(True)
        self._cursor_annotations.append(ann)
        self.canvas.draw_idle()
        self._save_current_state()

    def _remove_cursor_annotation(self, event):
        for ann in reversed(self._cursor_annotations):
            contained, _ = ann.contains(event)
            if contained:
                ann.remove()
                self._cursor_annotations.remove(ann)
                self.canvas.draw_idle()
                self._save_current_state()
                return True
        return False

    def _find_nearest_point(self, event):
        if event.x is None or event.y is None:
            return None
        ex_disp, ey_disp = event.x, event.y
        best_dist = float('inf')
        best_result = None
        for x_data, y_data, label, color, ax in self._cursor_line_data:
            if len(x_data) == 0:
                continue
            x_disp, y_disp = ax.transData.transform(
                np.column_stack([x_data, y_data])).T
            dist = np.sqrt((x_disp - ex_disp) ** 2 + (y_disp - ey_disp) ** 2)
            idx = int(np.argmin(dist))
            if dist[idx] < best_dist and dist[idx] < CURSOR_PICK_RADIUS:
                best_dist = dist[idx]
                best_result = (x_data[idx], y_data[idx], label, color, ax)
        return best_result

    def _get_ax2_ylim_safe(self):
        if hasattr(self, 'ax2') and self.ax2 is not None:
            return self.ax2.get_ylim()
        return None

    def _save_annotations_data(self):
        result = []
        for ann in self._cursor_annotations:
            try:
                result.append({
                    'text': ann.get_text(),
                    'xy': ann.xy,
                    'xytext': getattr(ann, 'xyann', (15, 15)),
                    'ec': ann.get_bbox_patch().get_edgecolor(),
                    'arrow_color': ann.arrow_patch.get_facecolor() if ann.arrow_patch else None,
                    'axes': 'ax2' if ann.axes is self.ax2 else 'ax1',
                })
            except Exception:
                traceback.print_exc()
        return result

    def _restore_annotations_data(self, saved_annotations):
        for ca in saved_annotations:
            try:
                arrow_color = ca.get('arrow_color', 'black')
                xy = ca.get('xy', (ca.get('x', 0), ca.get('y', 0)))
                target_ax = self.ax2 if ca.get('axes') == 'ax2' and self.ax2 is not None else self.ax
                ann = target_ax.annotate(
                    ca['text'], xy=xy,
                    xytext=ca.get('xytext', (15, 15)),
                    textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#ffffcc', alpha=0.9,
                              ec=ca.get('ec', 'black')),
                    arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.2),
                    fontsize=self.cursor_font_size, color='black', zorder=100)
                ann.draggable(True)
                self._cursor_annotations.append(ann)
            except Exception:
                traceback.print_exc()

    def _set_range_from_edits(self, has_pool2):
        try:
            if self.x_min_edit.text():
                self.ax.set_xlim(left=float(self.x_min_edit.text()))
            if self.x_max_edit.text():
                self.ax.set_xlim(right=float(self.x_max_edit.text()))
            if self.y1_min_edit.text():
                self.ax.set_ylim(bottom=float(self.y1_min_edit.text()))
            if self.y1_max_edit.text():
                self.ax.set_ylim(top=float(self.y1_max_edit.text()))
            if has_pool2 and self.ax2 is not None:
                if self.y2_min_edit.text():
                    self.ax2.set_ylim(bottom=float(self.y2_min_edit.text()))
                if self.y2_max_edit.text():
                    self.ax2.set_ylim(top=float(self.y2_max_edit.text()))
        except ValueError:
            pass

    def _create_pool_item(self, data, display_text):
        pitem = QListWidgetItem(display_text)
        pitem.setData(Qt.UserRole, data)
        flag = data[3] if len(data) > 3 else None
        if flag == 'error':
            pitem.setForeground(Qt.red)
        elif flag == 'fuzzy':
            pitem.setForeground(QColor('#228b22'))
        return pitem

    def _show_empty_plot_message(self):
        self.ax.text(0.5, 0.5, '数据池为空，请双击传感器添加',
                     transform=self.ax.transAxes, ha='center', va='center',
                     fontsize=14, color='gray')


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('MultiPlotAnalyzer')
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.75), int(screen.height() * 0.75))
        self.data_tabs = []

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        top_bar = QWidget()
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(4, 2, 4, 2)
        top_bar_layout.setSpacing(4)

        self.settings_btn = QToolButton()
        self.settings_btn.setText('设置')
        self.settings_btn.setMinimumHeight(22)
        self.settings_btn.setPopupMode(QToolButton.InstantPopup)
        self.settings_btn.setStyleSheet(
            'QToolButton { font-size: 8pt; padding: 0 6px; border: 1px solid #ccc; '
            'border-radius: 2px; background: #f5f5f5; }'
            'QToolButton::menu-indicator { image: none; }'
            'QToolButton:hover { background: #e0e0e0; }'
        )
        settings_menu = QMenu()
        settings_menu.addAction('设置线宽', self._on_set_line_width)
        settings_menu.addAction('游标字号', self._on_set_cursor_font_size)
        settings_menu.addAction('图例字号', self._on_set_legend_font_size)
        settings_menu.addSeparator()
        settings_menu.addAction('导出图像配置', self._on_export_images)
        settings_menu.addAction('导入图像配置', self._on_import_images)
        settings_menu.addSeparator()
        settings_menu.addAction('导出为Origin格式', self._on_export_origin)
        settings_menu.addAction('一键导出所有图片', self._on_export_image)
        self.settings_btn.setMenu(settings_menu)
        top_bar_layout.addWidget(self.settings_btn)

        self.disclaimer_btn = QPushButton('免责声明')
        self.disclaimer_btn.setMinimumHeight(22)
        self.disclaimer_btn.setStyleSheet(
            'QPushButton { font-size: 8pt; padding: 0 4px; border: 1px solid #ccc; '
            'border-radius: 2px; background: #f5f5f5; }'
            'QPushButton:hover { background: #e0e0e0; }'
        )
        self.disclaimer_btn.clicked.connect(self.show_disclaimer)
        top_bar_layout.addWidget(self.disclaimer_btn)

        self.help_btn = QToolButton()
        self.help_btn.setText('帮助')
        self.help_btn.setMinimumHeight(22)
        self.help_btn.setPopupMode(QToolButton.InstantPopup)
        self.help_btn.setStyleSheet(
            'QToolButton { font-size: 8pt; padding: 0 6px; border: 1px solid #ccc; '
            'border-radius: 2px; background: #f5f5f5; }'
            'QToolButton::menu-indicator { image: none; }'
            'QToolButton:hover { background: #e0e0e0; }'
        )
        help_menu = QMenu()
        help_menu.addAction('关于', self.show_about)
        help_menu.addAction('使用说明', self.show_usage)
        self.help_btn.setMenu(help_menu)
        top_bar_layout.addWidget(self.help_btn)

        top_bar_layout.addStretch()
        layout.addWidget(top_bar)

        self.drop_area = DropArea()
        self.drop_area.file_dropped.connect(self._on_file_dropped)
        layout.addWidget(self.drop_area)

        self.toggle_btn = QPushButton('切换到绘图视角')
        self.toggle_btn.setMinimumHeight(32)
        self.toggle_btn.setStyleSheet('font-size: 10pt;')
        self.toggle_btn.clicked.connect(self._on_toggle_view)
        layout.addWidget(self.toggle_btn)

        self.table_search = QLineEdit()
        self.table_search.setPlaceholderText('搜索所有文件数据...')
        self.table_search.setClearButtonEnabled(True)
        self.table_search.setStyleSheet('font-size: 9pt; padding: 3px 6px;')
        self.table_search.textChanged.connect(self._on_table_search)
        layout.addWidget(self.table_search)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        self.tab_widget = QTabWidget()
        self.tab_widget.setTabsClosable(True)
        self.tab_widget.currentChanged.connect(self._on_table_tab_changed)
        self.tab_widget.tabCloseRequested.connect(self._on_tab_close)
        self.stack.addWidget(self.tab_widget)

        self.custom_tab = CustomTab(data_tabs_ref=self.data_tabs)
        self.tab_widget.addTab(self.custom_tab, '自定义')
        self.tab_widget.tabBar().setTabButton(0, QTabBar.RightSide, None)
        self.data_tabs.append(self.custom_tab)

        self.plot_view = PlotView()
        self.plot_view.set_data_tabs(self.data_tabs)
        self.stack.addWidget(self.plot_view)

    def _on_toggle_view(self):
        if self.stack.currentIndex() == 0:
            self.plot_view.refresh_sensor_list()
            self.stack.setCurrentIndex(1)
            self.toggle_btn.setText('切换到表格视角')
            self.table_search.hide()
        else:
            self.stack.setCurrentIndex(0)
            self.toggle_btn.setText('切换到绘图视角')
            self.table_search.show()

    def _on_table_search(self, text):
        self._table_filter_text = text
        self._filter_table_columns()

    def _on_table_tab_changed(self, index):
        if hasattr(self, '_table_filter_text'):
            self._filter_table_columns()

    def _filter_table_columns(self):
        text = getattr(self, '_table_filter_text', '')
        tab = self.tab_widget.currentWidget()
        if not isinstance(tab, DataTab):
            return
        model = tab.table.model()
        if model is None:
            return
        col_count = model.columnCount()
        keyword = text.strip().lower()
        if not keyword:
            for col in range(col_count):
                tab.table.setColumnHidden(col, False)
            return
        for col in range(col_count):
            header = model.headerData(col, Qt.Horizontal, Qt.DisplayRole)
            if col == 0 or (header is not None and keyword in str(header).lower()):
                tab.table.setColumnHidden(col, False)
            else:
                tab.table.setColumnHidden(col, True)

    def _on_set_line_width(self):
        current = self.plot_view.line_width
        value, ok = QInputDialog.getDouble(
            self, '设置线宽', '线宽:', current, 0.1, 10.0, 1)
        if ok:
            self.plot_view.line_width = value
            if self.plot_view.data_pool1.count() > 0 or self.plot_view.data_pool2.count() > 0:
                self.plot_view._on_plot()

    def _on_set_cursor_font_size(self):
        current = self.plot_view.cursor_font_size
        value, ok = QInputDialog.getInt(
            self, '游标字号', '字号:', current, 4, 24, 1)
        if ok:
            self.plot_view.cursor_font_size = value

    def _on_set_legend_font_size(self):
        current = self.plot_view.legend_font_size
        value, ok = QInputDialog.getInt(
            self, '图例字号', '字号:', current, 4, 24, 1)
        if ok:
            self.plot_view.legend_font_size = value
            if self.plot_view.data_pool1.count() > 0 or self.plot_view.data_pool2.count() > 0:
                self.plot_view._on_plot()

    def _on_export_images(self):
        images_data = self.plot_view.build_images_data()
        formulas_data = self.custom_tab.build_formulas_data()
        export_obj = {
            'version': 4,
            'images': images_data,
            'formulas': formulas_data
        }
        path, _ = QFileDialog.getSaveFileName(
            self, '导出配置', '', 'JSON (*.json)')
        if not path:
            return
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(export_obj, f, ensure_ascii=False, indent=2)

    def _on_import_images(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '导入配置', '', 'JSON (*.json)')
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                import_obj = json.load(f)
        except Exception:
            return

        has_fml_error, has_fml_fuzzy = self.custom_tab.process_formulas_import(
            import_obj.get('formulas', []))
        has_img_error, has_img_fuzzy = self.plot_view.process_images_import(
            import_obj.get('images', []))

        self.plot_view.refresh_sensor_list()

        messages = []
        if has_img_error or has_fml_error:
            parts = []
            if has_img_error:
                parts.append('部分图像传感器')
            if has_fml_error:
                parts.append('部分公式变量')
            messages.append(f'{"、".join(parts)}未找到，对应项已标记为红色。')
        if has_img_fuzzy or has_fml_fuzzy:
            parts = []
            if has_img_fuzzy:
                parts.append('部分图像传感器')
            if has_fml_fuzzy:
                parts.append('部分公式变量')
            messages.append(f'{"、".join(parts)}通过模糊匹配找到，对应项已标记为绿色，请确认是否正确。')
        if messages:
            QMessageBox.information(self, '导入结果', '\n'.join(messages))

    def _on_export_origin(self):
        self.plot_view.export_origin_txt()

    def _on_export_image(self):
        self.plot_view.export_all_images()

    def show_about(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('关于')
        dialog.resize(550, 420)
        layout = QVBoxLayout()
        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setHtml(
            f'<h3>多传感器时序数据可视化分析工具 v{__version__}</h3>'
            '<p>作者: StupidMoonlight<br>'
            "GitHub: <a href='https://github.com/StupidMoonlight'>https://github.com/StupidMoonlight</a></p>"
            '<p>用于拖入多个传感器数据文件（txt/csv/xlsx/xls），进行多传感器时域可视化分析和对比。</p>'
            '<h4>v2.3.0 更新内容：</h4>'
            '<ul>'
            '<li><b>一键导出图片修复</b>：修复一键导出所有图片时可能出现的程序闪退问题</li>'
            '<li><b>导出逻辑统一</b>：一键导出与单张保存共用同一保存逻辑，自动按画布名称命名文件</li>'
            '<li><b>文件名兼容</b>：自动命名时清理 Windows 非法字符，避免保存失败</li>'
            '</ul>'
            '<h4>v2.2.0 更新内容：</h4>'
            '<ul>'
            '<li><b>数据游标修复</b>：双数据池纵坐标差异大时游标也能准确吸附曲线，箭头不再偏移</li>'
            '<li><b>图像配置导入修复</b>：导入含公式的配置时，绘图视角正确匹配"自定义"公式结果</li>'
            '</ul>'
            '<h4>v2.1.0 更新内容：</h4>'
            '<ul>'
            '<li><b>新增 CSV 格式支持</b>：支持 .csv 文件拖放加载，自动识别 UTF-8/GBK 编码与逗号分隔</li>'
            '<li><b>兼容普通 Excel 数据格式</b>：首行即列名、无中文双层表头的 Excel 也能自动识别</li>'
            '<li><b>时间列自动识别</b>：第一列名称含"时间"两字即默认为时间列，无需手动指定</li>'
            '</ul>'
            '<h4>v2.0.0 更新内容：</h4>'
            '<ul>'
            '<li><b>自定义公式计算</b>：新增"自定义"标签页，支持基于已加载传感器数据创建数学公式，实现时间对齐的传感器间运算</li>'
            '<li>公式编辑器：支持变量声明（别名→文件:传感器），表达式编写（+、-、*、/、//、%、** 及 sqrt、abs、sin、cos、tan、log、log10、exp 等），结果命名</li>'
            '<li>公式管理：添加/编辑/删除公式，公式列表实时显示，计算结果自动写入新表格</li>'
            '<li>循环依赖检测：添加或编辑公式时自动检测公式间的循环引用，防止死循环</li>'
            '<li>图像配置导出/导入：支持公式结果作为传感器参与导出/导入，跨试车数据复用</li>'
            '<li>传感器搜索框改进：修复搜索栏回车删行 BUG，搜索后下拉列表静默过滤，流畅输入不打断</li>'
            '</ul>'
            '<h4>v1.0.0 更新内容：</h4>'
            '<ul>'
            '<li>多文件拖放加载（最多5个），支持 txt/xlsx/xls，自动识别双层表头和编码</li>'
            '<li>双数据池 + 双Y轴设计，传感器可在数据池间自由转移，右键上移/下移排序</li>'
            '<li>四种交互模式：框选放大、数据游标标注、波动范围分析（线性趋势+2σ）、一键还原</li>'
            '<li>多图像配置管理：创建/切换/重命名/删除图像，右键上移/下移排序</li>'
            '<li>Ctrl+Z 撤回功能（最多3步），覆盖数据池和图像列表操作</li>'
            '<li>表格视角搜索：按传感器名称在所有文件中检索，自动隐藏不匹配列</li>'
            '<li>图像配置导出/导入（JSON格式），传感器自动匹配+模糊匹配</li>'
            '<li>导出为 Origin 可读 TXT 格式（时间对齐 + 线性插值，同名传感器加文件名区分）</li>'
            '<li>传感器搜索过滤、高亮定位、名称重命名</li>'
            '<li>线宽调节、右键菜单、帮助/免责声明</li>'
            '</ul>'
        )
        layout.addWidget(text_edit)
        close_btn = QPushButton('关闭')
        close_btn.clicked.connect(dialog.close)
        layout.addWidget(close_btn)
        dialog.setLayout(layout)
        dialog.exec_()

    def show_usage(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('使用说明')
        dialog.resize(650, 480)
        layout = QVBoxLayout()
        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setHtml(
            '<h3>【使用说明】</h3>'
            '<h4>1. 加载数据文件：</h4>'
            '<ul>'
            '<li>将<b> .txt / .csv / .xlsx / .xls </b>文件拖入窗口顶部的拖放区域（最多5个文件）。</li>'
            '<li>程序自动识别分隔符（Tab/空格/逗号）和表头，支持GBK/UTF-8编码。</li>'
            '<li>Excel文件支持<b>双层表头</b>（第0行=代号，第1行=中文名）和<b>单行表头</b>（首行即列名）。</li>'
            '<li>第一列名称含<b>"时间"</b>两字时，自动识别为时间列。</li>'
            '</ul>'
            '<h4>2. 切换到绘图视角：</h4>'
            '<ul>'
            '<li>数据加载后，点击<b>"切换到绘图视角"</b>按钮进入绘图界面。</li>'
            '<li>左侧为传感器树（按文件分组），右侧为图像列表和双数据池。</li>'
            '</ul>'
            '<h4>3. 选择传感器到数据池：</h4>'
            '<ul>'
            '<li>在传感器树中<b>双击</b>传感器名称，将其加入<b>数据池1</b>（左Y轴）。</li>'
            '<li>使用 <b>↓ 移到池2</b> / <b>↑ 移到池1</b> 按钮在数据池间转移传感器。</li>'
            '<li>可在搜索框中输入关键词快速定位、高亮传感器。</li>'
            '</ul>'
            '<h4>4. 数据池管理：</h4>'
            '<ul>'
            '<li>双击数据池中的传感器可<b>移除</b>，右键菜单可<b>重命名</b>。</li>'
            '<li>右键菜单 <b>上移/下移</b> 调整传感器在绘图中的显示顺序。</li>'
            '<li>数据池标题可自定义（对应Y轴标签）。</li>'
            '</ul>'
            '<h4>5. 图像管理：</h4>'
            '<ul>'
            '<li>点击<b>"创建新图像"</b>创建新的绘图配置，可保存不同的传感器组合。</li>'
            '<li>右键图像名称可<b>上移/下移</b>调整图像排列顺序，也可<b>重命名</b>或<b>删除</b>（临时画布不可删除）。</li>'
            '<li>设置菜单中可<b>导出/导入图像配置</b>（JSON格式），便于跨试车数据复用。导入时自动按传感器名匹配，冲突时文件名模糊匹配（绿色标注），缺失标红。</li>'
            '</ul>'
            '<h4>6. 绘图交互：</h4>'
            '<ul>'
            '<li><b>框选放大</b>：拖拽红色矩形放大选定区域。</li>'
            '<li><b>数据游标</b>：悬停显示数据点坐标，点击固定标注。</li>'
            '<li><b>波动范围</b>：拖拽蓝色矩形打开波动分析弹窗（线性趋势拟合 + 2σ统计）。</li>'
            '<li><b>还原</b>：一键恢复初始视图。</li>'
            '</ul>'
            '<h4>7. 表格视角搜索：</h4>'
            '<ul>'
            '<li>切换至<b>表格视角</b>，在搜索框中输入传感器名称关键词。</li>'
            '<li>自动在所有已加载文件中匹配表头，仅显示匹配的列（时间列始终保留）。</li>'
            '<li>切换文件标签页时自动刷新搜索结果。</li>'
            '</ul>'
            '<h4>8. 撤消操作：</h4>'
            '<ul>'
            '<li>在绘图视角下，按 <b>Ctrl+Z</b> 可撤消最近的数据池或图像列表操作。</li>'
            '<li>最多保留 <b>3 步</b>撤消记录。</li>'
            '</ul>'
            '<h4>9. 导出数据：</h4>'
            '<ul>'
            '<li>设置菜单 → <b>导出为Origin格式</b>：将当前所有选中传感器导出为Tab分隔TXT，首列Time，兼容Origin直接导入。同名传感器自动追加文件名，不同采样率自动线性插值对齐。</li>'
            '</ul>'
            '<h4>10. 其他：</h4>'
            '<ul>'
            '<li>设置菜单 → <b>设置线宽</b>：调整绘图曲线的线宽。</li>'
            '<li>帮助按钮 → <b>使用说明</b>：查看本文档。</li>'
            '<li>帮助按钮 → <b>关于</b>：查看版本和作者信息。</li>'
            '</ul>'
            '<h4>11. 自定义公式计算：</h4>'
            '<ul>'
            '<li>切换至<b>"自定义"标签页</b>，点击<b>"添加公式"</b>打开公式编辑器。</li>'
            '<li><b>变量声明</b>：为每个要参与计算的传感器指定一个别名（如 a、b），选择对应的文件和传感器列。</li>'
            '<li><b>表达式编写</b>：使用已声明的别名编写数学表达式，支持运算符 +、-、*、/、//、%、** 及数学函数 sqrt、abs、sin、cos、tan、log、log10、exp、square、sign、min、max、clip。</li>'
            '<li><b>结果命名</b>：为计算结果指定一个有意义的列名。</li>'
            '<li>公式支持<b>链式引用</b>：公式A的结果可作为公式B的输入变量（程序自动检测循环引用并阻止）。</li>'
            '<li>公式列表显示每条公式的表达式和变量，计算结果自动写入表格。</li>'
            '<li>公式结果可被其他文件的传感器一样在绘图视角中使用（双击加入数据池）。</li>'
            '<li>图像配置导出/导入：全部公式配置随图像配置一起导出/导入，实现跨试车数据复用。</li>'
            '</ul>'
        )
        layout.addWidget(text_edit)
        close_btn = QPushButton('关闭')
        close_btn.clicked.connect(dialog.close)
        layout.addWidget(close_btn)
        dialog.setLayout(layout)
        dialog.exec_()

    def show_disclaimer(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('免责声明')
        dialog.resize(550, 350)
        layout = QVBoxLayout()
        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setHtml(
            '<h3>免责声明</h3>'
            '<p>1. 本软件由作者独立开发，仅供学习和研究使用，不提供任何形式的明示或暗示的保证。</p>'
            '<p>2. 用户使用本软件进行数据分析所产生的结果，由用户自行负责。作者不对分析结果的准确性、可靠性或适用性作任何保证。</p>'
            '<p>3. 在任何情况下，作者或版权持有人均不对因使用本软件而产生的任何直接的、间接的、偶然的、特殊的或后果性的损害承担责任。</p>'
            '<p>4. 本软件的使用者应遵守相关法律法规，不得将本软件用于非法目的。使用者违反法律法规所产生的后果由使用者自行承担。</p>'
            '<p>5. 本软件的分析结果仅供参考，不应作为工程决策的唯一依据。对于涉及安全的工程应用，请使用经过认证的专业分析工具。</p>'
        )
        layout.addWidget(text_edit)
        close_btn = QPushButton('关闭')
        close_btn.clicked.connect(dialog.close)
        layout.addWidget(close_btn)
        dialog.setLayout(layout)
        dialog.exec_()

    def _on_file_dropped(self, filepath):
        if sum(1 for t in self.data_tabs if isinstance(t, DataTab)) >= MAX_TABS:
            return

        for tab in self.data_tabs:
            if tab.filepath == filepath:
                return

        tab = DataTab(filepath)
        self.data_tabs.append(tab)
        idx = self.tab_widget.addTab(tab, tab.filename[:30])
        self.tab_widget.setCurrentIndex(idx)
        tab.load_and_display()
        self._filter_table_columns()
        if self.stack.currentIndex() == 1:
            self.plot_view.refresh_sensor_list()

    def _on_tab_close(self, index):
        tab = self.tab_widget.widget(index)
        if isinstance(tab, CustomTab):
            return
        self.data_tabs.remove(tab)
        self.tab_widget.removeTab(index)
        tab.deleteLater()
        if self.stack.currentIndex() == 1:
            self.plot_view.refresh_sensor_list()

    def closeEvent(self, event):
        plt.close('all')
        super().closeEvent(event)