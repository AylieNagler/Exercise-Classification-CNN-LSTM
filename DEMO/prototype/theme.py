"""
Aylie Lapierre Nagler
Student #: 0439007
COMP-3704
Project 4 — AI Personal Trainer (prototype app)
2026-12-03
"""

from PySide6.QtGui import QFont, QFontDatabase


# Colours (change ACCENT here to try another brand colour)
ACCENT = '#C2410C'
ACCENT_ON_DARK = '#EA580C'
WARNING = '#FACC15'

# Light screens (home, preview, summary, settings)
LIGHT_BG = '#F5F4F1'
LIGHT_SURFACE = '#FFFFFF'
LIGHT_LINE = '#D9D7D2'
LIGHT_TEXT = '#161616'
LIGHT_MUTED = '#5C5A55'

# Dark focus mode (live screens)
DARK_BG = '#121212'
DARK_LINE = '#2E2E2E'
DARK_TEXT = '#F4F4F4'
DARK_MUTED = '#A3A3A3'

# Condensed display fonts to try, first one installed wins
# (Bahnschrift ships with Windows 10 and 11)
DISPLAY_FAMILIES = ['Barlow Condensed', 'Bahnschrift SemiBold Condensed',
                    'Bahnschrift', 'Arial Narrow']
BODY_FAMILY = 'Segoe UI'


# Define function to build a display font
def display_font(size):
    """
    Make a bold condensed font for headings and big numbers

    Parameters:
        size (int point size)

    Returns:
        QFont
    """

    # Use the first condensed family that is installed
    installed = set(QFontDatabase.families())
    family = next((name for name in DISPLAY_FAMILIES if name in installed), BODY_FAMILY)

    # Make it bold and condensed
    font = QFont(family, size)
    font.setWeight(QFont.Weight.Bold)
    font.setStretch(QFont.Stretch.Condensed)
    return font


# Define function to apply the fonts and style sheet to the app
def apply_theme(app):
    """
    Set the body font and the style sheet on the whole app

    Parameters:
        app (QApplication)

    Returns:
        none
    """

    # Body font set on the app so widget fonts can still override it
    app.setFont(QFont(BODY_FAMILY, 10))
    app.setStyleSheet(STYLE)


# Style sheet for the whole app, keyed by object names set in the pages
STYLE = f"""
QWidget {{ color: {LIGHT_TEXT}; }}
QWidget#lightPage {{ background: {LIGHT_BG}; }}
QWidget#header {{ background: {LIGHT_SURFACE}; border-bottom: 1px solid {LIGHT_LINE}; }}
QPushButton#tab {{ border: none; border-bottom: 2px solid transparent;
    padding: 0 14px; color: {LIGHT_MUTED}; background: transparent; }}
QPushButton#tab:checked {{ border-bottom: 2px solid {ACCENT}; color: {LIGHT_TEXT};
    font-weight: 600; }}
QLabel#muted {{ color: {LIGHT_MUTED}; }}
QLabel#columnHead {{ color: {LIGHT_MUTED}; font-size: 12px; font-weight: 600; }}
QFrame#rule {{ background: {LIGHT_LINE}; max-height: 1px; min-height: 1px; }}
QFrame#ruleDark {{ background: {LIGHT_TEXT}; max-height: 1px; min-height: 1px; }}
QPushButton#row {{ text-align: left; border: none; border-bottom: 1px solid {LIGHT_LINE};
    padding: 12px; background: transparent; }}
QPushButton#row:hover {{ background: #ECEAE6; }}
QPushButton#primary {{ background: {ACCENT}; color: #FFFFFF; border: none;
    border-radius: 4px; font-weight: 600; font-size: 15px; padding: 0 24px; }}
QPushButton#primary:hover {{ background: #A8380A; }}
QPushButton#secondary {{ background: transparent; border: 2px solid {LIGHT_TEXT};
    border-radius: 4px; font-weight: 600; font-size: 15px; padding: 0 20px; }}
QPushButton#link {{ border: none; background: transparent; color: {LIGHT_MUTED};
    text-align: left; padding: 4px 0; }}
QScrollArea#lightScroll {{ background: {LIGHT_BG}; }}
QPlainTextEdit#historyLog {{ background: {LIGHT_SURFACE}; border: 1px solid {LIGHT_LINE};
    border-radius: 4px; padding: 6px; }}
QWidget#darkPage {{ background: {DARK_BG}; }}
QWidget#darkPage QLabel {{ color: {DARK_TEXT}; }}
QWidget#darkPage QLabel#mutedDark {{ color: {DARK_MUTED}; }}
QWidget#darkPage QPushButton {{ color: {DARK_TEXT}; background: transparent;
    border: 1px solid #3A3A3A; border-radius: 4px; padding: 0 16px; min-height: 40px; }}
QWidget#darkPage QPushButton:checked {{ background: #2A2A2A; }}
QWidget#video {{ background: #000000; }}
QWidget#darkBar {{ background: #000000; border-top: 1px solid {DARK_LINE}; }}
QWidget#rail {{ border-left: 1px solid {DARK_LINE}; }}
QWidget#darkPage QPlainTextEdit#predictionLog {{ background: #0B0B0B; color: {DARK_TEXT};
    border: 1px solid {DARK_LINE}; border-radius: 4px; padding: 6px; }}
QWidget#darkPage QScrollBar:vertical {{ background: transparent; width: 8px; }}
QWidget#darkPage QScrollBar::handle:vertical {{ background: #3A3A3A; border-radius: 4px;
    min-height: 24px; }}
QWidget#darkPage QScrollBar::add-line, QWidget#darkPage QScrollBar::sub-line {{ height: 0; }}
QFrame#ruleNight {{ background: {DARK_LINE}; max-height: 1px; min-height: 1px; }}
QProgressBar {{ border: none; background: {DARK_LINE}; max-height: 4px; min-height: 4px; }}
QProgressBar::chunk {{ background: {ACCENT_ON_DARK}; }}
QProgressBar#paused::chunk {{ background: {WARNING}; }}
QProgressBar#light {{ background: #E3E1DC; }}
QProgressBar#light::chunk {{ background: {ACCENT}; }}
QCheckBox {{ spacing: 10px; font-size: 15px; }}
"""
