import argparse
from utils import (
    create_directories_for_results,
    get_and_save_metadata,
    inspect_input_data_directory,
    present_czi_chunks,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=str, default="data", help="The directory containing the input data.")
    parser.add_argument("--results-dir", type=str, default="results", help="The directory containing the results.")
    parser.add_argument(
        "--present",
        action="store_true",
        help="Show layer-0 chunks and wait for a key or click between them.",
    )
    parser.add_argument(
        "--division",
        choices=("stride", "tile"),
        default="stride",
        help="Chunk grid. stride covers each pixel once. tile overlaps by the acquisition overlap.",
    )
    parser.add_argument("--gui", action="store_true", help="Open the chunk browser.")
    args = parser.parse_args()

    if args.gui:
        from gui.window import main as launch_gui

        raise SystemExit(launch_gui(results_dir=args.results_dir))
    else:
        _, input_paths = inspect_input_data_directory(args.data_dir, ".czi")

        output_paths = create_directories_for_results(args.results_dir, input_paths)

        presenting = args.present
        for i, p in enumerate(input_paths):
            metadata = get_and_save_metadata(p, output_paths[i])
            if presenting:
                presenting = present_czi_chunks(p, metadata, division=args.division)