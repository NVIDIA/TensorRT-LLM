# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""trtllm-atrium profiles [--root DIR] list | explain KEY | validate | affected PATH ... | env SPEC --role ROLE"""

import argparse
import sys

from .key import ROLES
from .resolve import Resolver


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="trtllm-atrium profiles", description="keyed deployment profiles")
    ap.add_argument("--root", default=None, help="the deployments folder (default: ATRIUM_DEPLOYMENTS, else the package's own)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every key with a profile, and its status")
    ex = sub.add_parser("explain", help="a key's resolved values, each with the file:line it came from")
    ex.add_argument("key")
    sub.add_parser("validate", help="load and resolve everything; exit 1 on any error")
    af = sub.add_parser("affected", help="the keys a change to these paths can affect")
    af.add_argument("paths", nargs="+")
    en = sub.add_parser("env", help="a role's <role>.rank.* values as shell lines a launcher evaluates before it "
                                    "starts that role's workers (export NAME=\"${NAME:-value}\", each with its "
                                    "file:line): the environment's own values win")
    en.add_argument("spec", help="a key, engine/model/system/ctx/gen/workload, or one facet, DIMENSION=VALUE")
    en.add_argument("--role", required=True, choices=ROLES)
    a = ap.parse_args(argv)
    if a.cmd == "env":
        from .rankenv import env_lines

        try:
            print("\n".join(env_lines(a.spec, a.role, a.root)))
        except ValueError as exc:
            print(f"profiles env: {exc}", file=sys.stderr)
            return 1
        return 0
    r = Resolver(a.root)
    if a.cmd == "validate":
        errs = r.validate()
        for e in errs:
            print(e)
        print(f"profiles: {len(r.keys())} keys, {len(r.facets)} facets, {len(r.rules)} rules, {len(errs)} errors")
        return 1 if errs else 0
    if r.errors:
        print("\n".join(r.errors), file=sys.stderr)
        return 1
    if a.cmd == "list":
        for k in r.keys():
            print(f"{k}  {r.key_files[k].data.get('status')}")
    elif a.cmd == "explain":
        print("\n".join(r.explain(a.key)))
    elif a.cmd == "affected":
        for k in sorted(r.affected(a.paths), key=str):
            print(k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
