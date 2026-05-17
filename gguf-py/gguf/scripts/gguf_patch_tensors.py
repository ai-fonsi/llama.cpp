#!/usr/bin/env python3
"""
Copy a GGUF file, replacing selected tensors with those from a donor GGUF.

Preserves all metadata and tensor data from the base file except for tensors
whose names match one of the `--patch` regex patterns; for those, the tensor's
shape, dtype, and raw byte data are taken from the donor file.

Example:
    gguf_patch_tensors.py base.gguf donor-F16.gguf out.gguf \\
        --patch 'blk\\..*\\.attn_k\\.weight'
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

from tqdm import tqdm

if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf

logger = logging.getLogger("gguf-patch-tensors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base",  type=Path, help="Source GGUF (most tensors copied from here)")
    parser.add_argument("donor", type=Path, help="Donor GGUF (selected tensors copied from here)")
    parser.add_argument("output", type=Path, help="Output GGUF path")
    parser.add_argument("--patch", action="append", required=True,
                        help="Regex matching tensor names to take from donor instead of base. May be repeated.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output without confirmation")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    patterns = [re.compile(p) for p in args.patch]

    if args.output.exists() and not args.force:
        logger.error(f"output {args.output} exists, pass --force to overwrite")
        sys.exit(1)

    logger.info(f"loading base:  {args.base}")
    base = gguf.GGUFReader(args.base, 'r')
    logger.info(f"loading donor: {args.donor}")
    donor = gguf.GGUFReader(args.donor, 'r')

    donor_by_name = {t.name: t for t in donor.tensors}

    arch_field = base.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else None
    if arch is None:
        logger.error("base file missing architecture metadata")
        sys.exit(1)

    writer = gguf.GGUFWriter(args.output, arch=arch, endianess=base.endianess)
    alignment_field = base.get_field(gguf.Keys.General.ALIGNMENT)
    if alignment_field is not None:
        writer.data_alignment = alignment_field.contents()

    for field in base.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    patched = []
    skipped_missing = []
    total_bytes = 0

    for t in base.tensors:
        take_from_donor = any(p.search(t.name) for p in patterns)
        if take_from_donor:
            src = donor_by_name.get(t.name)
            if src is None:
                skipped_missing.append(t.name)
                src = t
            else:
                patched.append((t.name, t.tensor_type.name, src.tensor_type.name,
                                t.n_bytes, src.n_bytes))
        else:
            src = t
        writer.add_tensor_info(src.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
        total_bytes += src.n_bytes

    if skipped_missing:
        logger.warning(f"{len(skipped_missing)} tensors matched --patch but not present in donor; kept from base")
        for name in skipped_missing[:5]:
            logger.warning(f"  missing in donor: {name}")
        if len(skipped_missing) > 5:
            logger.warning(f"  ... and {len(skipped_missing) - 5} more")

    logger.info(f"patching {len(patched)} tensors from donor")
    for name, src_type, donor_type, base_nb, donor_nb in patched[:5]:
        logger.info(f"  {name}: {src_type} ({base_nb} B) -> {donor_type} ({donor_nb} B)")
    if len(patched) > 5:
        logger.info(f"  ... and {len(patched) - 5} more")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    bar = tqdm(desc="writing", total=total_bytes, unit="B", unit_scale=True)
    for t in base.tensors:
        take_from_donor = any(p.search(t.name) for p in patterns)
        src = donor_by_name.get(t.name) if take_from_donor else None
        if src is None:
            src = t
        writer.write_tensor_data(src.data, tensor_endianess=base.endianess)
        bar.update(src.n_bytes)
    bar.close()

    writer.close()
    logger.info(f"wrote {args.output}")


if __name__ == '__main__':
    main()
