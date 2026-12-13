"""Entry point.
   python main.py                  -> open the GUI
   python main.py --cli [image]    -> run the pipeline without GUI
"""
import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        from src import pipeline
        path = sys.argv[2] if len(sys.argv) > 2 else pipeline.DEFAULT_IMAGE
        pipeline.run_pipeline(path)
    else:
        from gui.app import launch
        launch()


if __name__ == "__main__":
    main()
