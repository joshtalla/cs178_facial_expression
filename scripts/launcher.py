#!/usr/bin/env python3
"""
Script Launcher - Easy access to all utility scripts
"""

import os
import sys
import subprocess

def show_menu():
    """Display the script menu"""
    print("🚀 Emotion Recognition - Script Launcher")
    print("=" * 50)
    print("1. Quick Start Training")
    print("2. View Latest Results")
    print("3. Interactive Results Analysis")
    print("4. Display Simple Results")
    print("5. Launch Emotion Apps")
    print("6. Full Training (50 epochs)")
    print("7. Compare Models")
    print("8. Help")
    print("9. Exit")
    print("=" * 50)

def main():
    """Main menu loop"""
    while True:
        show_menu()
        try:
            choice = input("Select option (1-9): ").strip()
            
            if choice == '1':
                print("🚀 Starting Quick Training...")
                subprocess.run([sys.executable, "scripts/quick_start.py"])
            
            elif choice == '2':
                print("📊 Viewing Latest Results...")
                subprocess.run([sys.executable, "scripts/show_results.py"])
            
            elif choice == '3':
                print("🔍 Launching Interactive Analysis...")
                subprocess.run([sys.executable, "scripts/view_results.py"])
            
            elif choice == '4':
                print("📈 Displaying Simple Results...")
                subprocess.run([sys.executable, "scripts/display_results.py"])
            
            elif choice == '5':
                print("🎭 Launching Emotion Apps...")
                subprocess.run([sys.executable, "run.py", "app"])
            
            elif choice == '6':
                print("🎯 Starting Full Training...")
                subprocess.run([sys.executable, "run.py", "full"])
            
            elif choice == '7':
                print("📊 Comparing Models...")
                subprocess.run([sys.executable, "run.py", "compare"])
            
            elif choice == '8':
                print("📖 Showing Help...")
                subprocess.run([sys.executable, "run.py", "help"])
            
            elif choice == '9':
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please select 1-9.")
            
            print()  # Add spacing
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()