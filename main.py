import sys
# Fix WinError 1114: Import AI libraries (PyTorch/Ultralytics) BEFORE PyQt6 on Windows
import ultralytics # type: ignore
from PyQt6.QtWidgets import QApplication # type: ignore
from ui import Wizard # type: ignore

def main():
    app = QApplication(sys.argv)
    
    # Run Wizard
    wizard = Wizard()
    wizard.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
