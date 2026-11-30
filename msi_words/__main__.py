"""python -m msi_words [--work DIR] <stage> [options]

Stages, in order (each caches its output under the work directory and skips finished work):

  manifest --from CSV [--data-root DIR] [--classes CSV]
                                          check the cohort's files, copy the manifest into work/;
                                          --classes: region name -> NTL/CCA/HCC for other annotations
  msi                                     imzML -> nominal-mass spectra (msi/)
  register [--transforms CSV]             MSI -> scan -> H&E, annotations, QC (registration/);
                                          --transforms: pinned affines instead of VALIS
  export-transforms OUT                   write the registered MSI -> H&E affines
  encode MODEL                            H&E tile embeddings: conch, virchow2, uni2_h, plip
  preprocess                              pixel table, processed features, training sample
  part-a [agreement|features|clusters]    Part A (default: all three)
  part-b [--space conch|plip]             Part B: encoders, zero-shot evaluation, CIs, centring check
  loco [--space conch|plip]               Part B, leave one campaign out
  maps [--slides ...] [--space ...]       Part B prompt maps
  figures [--slide S] [--k K]             registration and cluster-map figures of one slide
  report                                  the paper's tables (results/paper/)

`build-manifest ROOT OUT [--metadata CSV]` writes a manifest from the study's folder layout.
"""

import argparse

from . import config


def main():
    ap = argparse.ArgumentParser(prog="msi_words", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work", help="work directory (default ./work)")
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("manifest")
    p.add_argument("--from", dest="source", required=True)
    p.add_argument("--data-root")
    p.add_argument("--classes", help="CSV name,class mapping annotation region names onto NTL / CCA / HCC")
    p = sub.add_parser("build-manifest")
    p.add_argument("root")
    p.add_argument("out")
    p.add_argument("--metadata")
    p = sub.add_parser("msi")
    p.add_argument("--slides", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("register")
    p.add_argument("--slides", nargs="*", help="(re-)register only these slides")
    p.add_argument("--transforms", help="CSV of pinned MSI -> H&E affines (cohort/transforms.csv) instead of VALIS")
    p = sub.add_parser("export-transforms")
    p.add_argument("out")
    p = sub.add_parser("encode")
    p.add_argument("model", choices=["conch", "virchow2", "uni2_h", "plip"])
    p.add_argument("--slides", nargs="*")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("preprocess")
    p = sub.add_parser("part-a")
    p.add_argument("parts", nargs="*", default=["agreement", "features", "clusters"])
    for name in ("part-b", "loco", "maps"):
        p = sub.add_parser(name)
        p.add_argument("--space", default="conch", choices=["conch", "plip"])
        if name == "maps":
            p.add_argument("--slides", nargs="*")
            p.add_argument("--encoder", default="cosine")
    p = sub.add_parser("figures")
    p.add_argument("--slide", default="19AG09659-11")
    p.add_argument("--k", type=int, default=6)
    sub.add_parser("report")
    args = ap.parse_args()
    config.set_work(args.work)

    if args.stage == "manifest":
        from . import manifest
        table = manifest.install(args.source, args.data_root, args.classes)
        print(f"{len(table)} slides, {table.patient.nunique()} patients -> {config.manifest_path()}")
    elif args.stage == "build-manifest":
        from . import manifest
        print(manifest.build_from_folders(args.root, args.out, args.metadata).to_string())
    elif args.stage == "msi":
        from . import msi
        msi.run(args.slides, args.overwrite)
    elif args.stage == "register":
        from . import registration
        registration.run(args.slides, args.transforms)
    elif args.stage == "export-transforms":
        from . import registration
        registration.export_transforms(args.out)
    elif args.stage == "encode":
        from . import encode
        encode.run(args.model, args.slides, args.batch_size, args.workers)
    elif args.stage == "preprocess":
        from . import preprocess
        preprocess.run()
    elif args.stage == "part-a":
        from . import part_a
        for part in args.parts:
            if part == "agreement":
                part_a.cka()
                part_a.cluster_agreement()
            else:
                getattr(part_a, part)()
    elif args.stage in ("part-b", "loco", "maps"):
        from . import part_b
        part_b.use_space(args.space)
        if args.stage == "part-b":
            part_b.run()
            part_b.confidence()
            part_b.centring_check()
        elif args.stage == "loco":
            part_b.run_loco()
        else:
            part_b.figure_maps(args.slides, args.encoder)
    elif args.stage == "figures":
        from . import figures
        figures.registration_figure(args.slide)
        figures.cluster_maps(args.slide, args.k)
    elif args.stage == "report":
        from . import report
        report.run()


if __name__ == "__main__":
    main()
