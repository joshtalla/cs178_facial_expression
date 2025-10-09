#!/usr/bin/env python3
"""
Emotion Detection App Launcher
Easy launcher for different application interfaces.
"""

import os
import sys
import subprocess
import argparse

def run_streamlit_app():
    """Launch the Streamlit web application"""
    print("🌐 Launching Streamlit Web App...")
    print("💡 The app will open in your default web browser")
    print("🔗 URL: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the server")
    print()
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "streamlit_app.py",
            "--server.address", "localhost",
            "--server.port", "8501",
            "--browser.gatherUsageStats", "false"
        ], cwd=os.path.dirname(__file__))
    except KeyboardInterrupt:
        print("\\n👋 Streamlit app stopped")
    except FileNotFoundError:
        print("❌ Error: Streamlit not installed. Run: pip install streamlit")

def run_desktop_app():
    """Launch the desktop GUI application"""
    print("🖥️  Launching Desktop GUI App...")
    print("💡 Use the interface to upload images or start webcam")
    print("⏹️  Close the window to exit")
    print()
    
    try:
        subprocess.run([sys.executable, "desktop_app.py"], cwd=os.path.dirname(__file__))
    except Exception as e:
        print(f"❌ Error launching desktop app: {e}")

def run_console_detector():
    """Launch the console-based emotion detector"""
    print("🎥 Launching Console Emotion Detector...")
    print("💡 This will start your webcam for real-time detection")
    print("🔑 Controls: 'q' to quit, 's' to save frame")
    print()
    
    try:
        subprocess.run([sys.executable, "emotion_detector.py"], cwd=os.path.dirname(__file__))
    except Exception as e:
        print(f"❌ Error launching console detector: {e}")

def check_requirements():
    """Check if required packages are installed"""
    print("🔍 Checking requirements...")
    
    required_packages = {
        'streamlit': 'Web app functionality',
        'opencv-python': 'Camera and image processing',
        'tensorflow': 'Machine learning model',
        'matplotlib': 'Desktop app charts',
        'plotly': 'Web app charts',
        'pillow': 'Image processing'
    }
    
    missing_packages = []
    
    for package, description in required_packages.items():
        try:
            if package == 'opencv-python':
                import cv2
            elif package == 'pillow':
                import PIL
            else:
                __import__(package)
            print(f"  ✅ {package} - {description}")
        except ImportError:
            print(f"  ❌ {package} - {description} (MISSING)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\\n📦 Install missing packages with:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    else:
        print("\\n✅ All requirements satisfied!")
        return True

def show_help():
    """Show help information"""
    print("🎭 Emotion Detection App Launcher")
    print("=" * 50)
    print()
    print("Available Applications:")
    print()
    print("1. 🌐 Web App (Streamlit)")
    print("   - User-friendly web interface")
    print("   - Upload images or take webcam photos")
    print("   - Interactive charts and visualizations")
    print("   - Run with: python app_launcher.py --web")
    print()
    print("2. 🖥️  Desktop App (tkinter)")
    print("   - Native desktop application")
    print("   - Real-time webcam processing")
    print("   - File upload and analysis")
    print("   - Run with: python app_launcher.py --desktop")
    print()
    print("3. 🎥 Console Detector")
    print("   - Command-line webcam interface")
    print("   - Real-time emotion detection")
    print("   - Minimal interface for testing")
    print("   - Run with: python app_launcher.py --console")
    print()
    print("Options:")
    print("  --check    Check if all requirements are installed")
    print("  --help     Show this help message")
    print()
    print("💡 Tips:")
    print("  - Make sure you have a trained model in the models/ directory")
    print("  - Ensure good lighting for best emotion detection")
    print("  - For webcam apps, allow camera permissions when prompted")

def main():
    """Main launcher function"""
    parser = argparse.ArgumentParser(description="Emotion Detection App Launcher")
    parser.add_argument("--web", action="store_true", help="Launch Streamlit web app")
    parser.add_argument("--desktop", action="store_true", help="Launch desktop GUI app")
    parser.add_argument("--console", action="store_true", help="Launch console detector")
    parser.add_argument("--check", action="store_true", help="Check requirements")
    parser.add_argument("--help-detailed", action="store_true", help="Show detailed help")
    
    args = parser.parse_args()
    
    # Change to app directory
    os.chdir(os.path.dirname(__file__))
    
    if args.help_detailed:
        show_help()
    elif args.check:
        check_requirements()
    elif args.web:
        if check_requirements():
            run_streamlit_app()
    elif args.desktop:
        if check_requirements():
            run_desktop_app()
    elif args.console:
        if check_requirements():
            run_console_detector()
    else:
        # Interactive mode
        print("🎭 Emotion Detection App Launcher")
        print("=" * 40)
        print()
        print("Choose an application to launch:")
        print("1. 🌐 Web App (Streamlit)")
        print("2. 🖥️  Desktop App (tkinter)")
        print("3. 🎥 Console Detector")
        print("4. 🔍 Check Requirements")
        print("5. ❓ Help")
        print("6. 🚪 Exit")
        print()
        
        while True:
            try:
                choice = input("Enter your choice (1-6): ").strip()
                
                if choice == "1":
                    if check_requirements():
                        run_streamlit_app()
                    break
                elif choice == "2":
                    if check_requirements():
                        run_desktop_app()
                    break
                elif choice == "3":
                    if check_requirements():
                        run_console_detector()
                    break
                elif choice == "4":
                    check_requirements()
                elif choice == "5":
                    show_help()
                elif choice == "6":
                    print("👋 Goodbye!")
                    break
                else:
                    print("❌ Invalid choice. Please enter 1-6.")
                    
            except KeyboardInterrupt:
                print("\\n👋 Goodbye!")
                break
            except EOFError:
                break

if __name__ == "__main__":
    main()