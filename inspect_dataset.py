import os
import sys
from roboflow import Roboflow
import yaml


def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: ROBOFLOW_API_KEY environment variable is not set.\n"
            "Set it before running, e.g.:\n"
            "  PowerShell: $env:ROBOFLOW_API_KEY='your_key_here'\n"
            "  bash/zsh:   export ROBOFLOW_API_KEY='your_key_here'",
            file=sys.stderr,
        )
        sys.exit(1)

    version_num = int(os.environ.get("ROBOFLOW_DATASET_VERSION", "13"))
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("keirinai").project("keirin-tracking")
    version = project.version(version_num)
    dataset = version.download("yolov8")

    print(f"Dataset location: {dataset.location}")

    # Read and print data.yaml content
    yaml_path = os.path.join(dataset.location, "data.yaml")
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            print("Classes:", data.get("names", []))
    except Exception as e:
        print(f"Error reading data.yaml: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
