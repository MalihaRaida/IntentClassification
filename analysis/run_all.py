"""Run the whole pipeline: agreement -> resolve -> gold -> distribution -> imbalance -> split."""
import argparse

import agreement
import config
import distribution
import gold
import imbalance
import resolve
import split


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", default=config.ANNOTATIONS_CSV,
                   help="CSV with key,annotator_code,item_id,labels,confidence")
    p.add_argument("--items", default=config.ITEMS_CSV, help="review_comment_collection.csv")
    args = p.parse_args()

    agreement.run(args.annotations)
    resolve.run(args.annotations)
    gold.run(args.annotations, args.items)
    distribution.run()
    imbalance.run()
    split.run()


if __name__ == "__main__":
    main()
