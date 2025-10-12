#!/usr/bin/env python3
"""
Main Launcher - Easy access to all emotion recognition tools
Simplified launcher for the organized script structure
"""

import os
import sys
import subprocess

def show_menu():
    """Display the main menu"""
    print("Emotion Recognition - Main Launcher")
    print("=" * 50)
    print("TRAINING:")
    print("1. Quick Training (5 epochs, ~10 minutes)")
    print("2. Full Training (100 epochs with early stopping)")
    print("3. Training Menu (interactive)")
    print()
    print("RESULTS:")
    print("4. View Latest Results")
    print("5. Detailed Analysis")
    print("6. Results Menu (interactive)")
    print()
    print("APPLICATIONS:")
    print("7. Desktop App")
    print("8. Web App") 
    print()
    print("OTHER:")
    print("9. Help")
    print("0. Exit")
    print("=" * 50)

def main():
    """Main menu loop"""
    while True:
        show_menu()
        try:
            choice = input("Select option (0-9): ").strip()
            
            if choice == '1':
                print("Starting Quick Training...")
                subprocess.run([sys.executable, "scripts/training.py", "--quick"])
            
            elif choice == '2':
                print("Starting Full Training...")
                subprocess.run([sys.executable, "scripts/training.py", "--full"])
            
            elif choice == '3':
                print("Opening Training Menu...")
                subprocess.run([sys.executable, "scripts/training.py", "--interactive"])
            
            elif choice == '4':
                print("Viewing Latest Results...")
                subprocess.run([sys.executable, "scripts/results.py", "--quick"])
            
            elif choice == '5':
                print("Opening Detailed Analysis...")
                subprocess.run([sys.executable, "scripts/results.py", "--detailed"])
            
            elif choice == '6':
                print("Opening Results Menu...")
                subprocess.run([sys.executable, "scripts/results.py", "--interactive"])
            
            elif choice == '7':
                print("Launching Desktop App...")
                subprocess.run([sys.executable, "run.py", "--desktop-app"])
            
            elif choice == '8':
                print("Launching Web App...")
                subprocess.run([sys.executable, "run.py", "--streamlit-app"])
            
            elif choice == '9':
                show_help()
            
            elif choice == '0':
                print("Goodbye!")
                break
            
            else:
                print("Invalid choice. Please select 0-9.")
            
            print()  # Add spacing
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

def show_help():
    """Show help information"""
    print("\nEmotion Recognition Help")
    print("=" * 50)
    print("SIMPLIFIED SCRIPT STRUCTURE:")
    print("• training.py - All training functions")
    print("• results.py - All results viewing")
    print("• launcher.py - This menu system")
    print()
    print("TRAINING OPTIONS:")
    print("• Quick: Fast 5-epoch training for testing")
    print("• Full: 100-epoch training with early stopping (best results)")
    print("• Interactive: Choose training type with menu")
    print()
    print("RESULTS OPTIONS:")
    print("• Quick view: Summary of latest results")
    print("• Detailed: Comprehensive analysis with plots")
    print("• Interactive: Browse all experiments")
    print()
    print("DIRECT USAGE:")
    print("python scripts/training.py --help")
    print("python scripts/results.py --help")
    print("python run.py --help")
    print()
    print("APPLICATIONS:")
    print("• Desktop App: Tkinter-based GUI")
    print("• Web App: Streamlit browser interface")

if __name__ == "__main__":
    # Change to project root
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(script_dir)
    
    main()