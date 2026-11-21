def main() -> None:
    try:
        from leakshap.gui.app import run
    except ImportError:
        print("The leakshap GUI is not built yet.")
        return
    run()


if __name__ == "__main__":
    main()
