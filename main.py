
from colorama import Fore
from query import query


def start():
    while True:
        instructions = (
            "Type your question and press ENTER. "
            "Type 'x' to go back to the MAIN menu.\n"
        )

        print(Fore.BLUE + "\n\x1B[3m" + instructions + "\x1B[0m")

        print("MENU")
        print("====")
        print("[1]- Ask a question")
        print("[2]- Exit")

        choice = input("Enter your choice: ")

        if choice == "1":
            ask()

        elif choice == "2":
            print("Goodbye!")
            break

        else:
            print("Invalid choice")


def ask():
    while True:
        user_input = input("Q: ")

        if user_input.lower() == "x":
            return

        response = query(user_input)

        print(Fore.BLUE + "===== FINAL ANSWER: =====" + Fore.RESET)
        print(Fore.WHITE + response + Fore.RESET)
        print("\n-------------------------------------------------")


if __name__ == "__main__":
    start()
