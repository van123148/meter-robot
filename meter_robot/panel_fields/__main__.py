"""Read all visible measurement rows on a full photo."""

import argparse
import json

import cv2
import torch

from . import DensePanelReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--gpu", action="store_true")
    opts = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reader = DensePanelReader(gpu=opts.gpu)
    event = reader.read(opts.image)
    print(
        json.dumps(
            event, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()
        )
    )


if __name__ == "__main__":
    main()
