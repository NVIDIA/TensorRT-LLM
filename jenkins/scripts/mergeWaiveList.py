# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
import os
import re
import sys

# Generate the merged waive list:
# 1. Parse the current MR waive list, and get the removed lines from the diff
# 2. Parse the TOT waive list
# 3. Merge the current MR waive list and TOT waive list, and remove the removed lines from the step 1


def get_add_and_remove_lines_from_diff_file(diff_file):
    with open(diff_file, 'r') as f:
        diff = f.read()
    lines = diff.split('\n')
    add_lines = [
        line[1:] + '\n' for line in lines
        if len(line) > 1 and line.startswith('+') and not line.startswith('+++')
    ]
    remove_lines = [
        line[1:] + '\n' for line in lines
        if len(line) > 1 and line.startswith('-') and not line.startswith('---')
    ]
    return add_lines, remove_lines


def parse_waive_txt(waive_txt):
    with open(waive_txt, 'r') as f:
        lines = f.readlines()
    waive_list = [line for line in lines if line.strip()]
    return waive_list


def write_waive_list(waive_list, output_file):
    with open(output_file, 'w') as f:
        for line in waive_list:
            f.write(line)


def merge_lists(cur_list, main_list, remove_lines):
    merged = list(dict.fromkeys(cur_list + main_list))
    for line in reversed(remove_lines):
        for i in range(len(merged) - 1, -1, -1):
            if merged[i] == line:
                merged.pop(i)
                break
    return merged


def merge_waive_list(cur_list, main_list, remove_lines, output_file):
    merged = merge_lists(cur_list, main_list, remove_lines)
    write_waive_list(merged, output_file)


MAINTENANCE_PIPELINES = {'pre_merge', 'post_merge', 'nightly_release', 'dryrun'}


def parse_maintenance_config(content: str,
                             source: str = '<maintenance>',
                             *,
                             strict: bool = True) -> list[dict]:
    """Validate PR changes or recover usable rules from a target or base."""

    def report_error(message: str) -> None:
        if strict:
            raise ValueError(message)
        print(f'WARNING: {message}', file=sys.stderr)

    lines = [line.strip() for line in content.splitlines()]
    # Older PRs require a plain Reason: header before any stage.
    header = next((line for line in lines if line and not line.startswith('#')),
                  '')
    shared_reason = ''
    if header.startswith('Reason:'):
        shared_reason = header.split(':', 1)[1].strip()
    elif strict:
        raise ValueError(
            f"{source}: The first non-empty, non-comment line must be 'Reason: <reason>'."
        )

    reason = ''
    rules = []
    for number, line in enumerate(lines, 1):
        location = f'{source}:{number}'
        if line.startswith(('# Reason:', 'Reason:')):
            reason = line.split(':', 1)[1].strip()
            if not reason:
                report_error(f'{location}: Maintenance reason is empty.')
                reason = shared_reason
            continue
        if not line or line.startswith('#'):
            continue
        if not reason:
            report_error(f'{location}: Stage requires a preceding reason.')
            continue
        pipelines = []
        if line.startswith('['):
            scope, separator, line = line[1:].partition(']')
            pipelines = [value.strip() for value in scope.split(',')]
            if (not separator or not all(pipelines)
                    or not set(pipelines) <= MAINTENANCE_PIPELINES
                    or len(set(pipelines)) != len(pipelines)):
                report_error(f'{location}: Invalid pipeline scope.')
                continue
            pipelines.sort()
            line = line.strip()
        if not re.fullmatch(r'[-+\w*]+', line, re.ASCII):
            report_error(f'{location}: Invalid stage pattern: {line!r}.')
            continue
        rule = dict(pipelines=pipelines, pattern=line, reason=reason)
        if rule not in rules:
            rules.append(rule)
    return rules


def write_maintenance_entries(rules, output_file):
    with open(output_file, 'w', encoding='utf-8') as output:
        json.dump({'rules': rules}, output, indent=2)
        output.write('\n')


def maintenance_base_content(content, diff):
    """Replace each changed PR block with its original lines."""
    headers = list(
        re.finditer(
            r'^@@ -\d+(?:,(?P<old_count>\d+))? '
            r'\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@[^\n]*\n?', diff,
            re.MULTILINE))
    if not headers:
        raise ValueError('Maintenance diff has no unified diff hunks.')

    current_lines = content.splitlines()
    base_lines = []
    cursor = 0
    for index, header in enumerate(headers):
        end = len(diff)
        if index + 1 < len(headers):
            end = headers[index + 1].start()
        changed_lines = diff[header.end():end].splitlines()
        old_lines = [
            line[1:] for line in changed_lines if line.startswith((' ', '-'))
        ]
        new_lines = [
            line[1:] for line in changed_lines if line.startswith((' ', '+'))
        ]
        old_count = int(header['old_count'] or 1)
        new_count = int(header['new_count'] or 1)
        if len(old_lines) != old_count or len(new_lines) != new_count:
            raise ValueError('Maintenance diff has an incomplete hunk.')

        start = int(header['new_start']) - (1 if new_count else 0)
        if start < cursor or start > len(current_lines):
            raise ValueError('Maintenance diff has an invalid hunk position.')
        if current_lines[start:start + new_count] != new_lines:
            raise ValueError('Maintenance diff does not match the PR file.')
        base_lines.extend(current_lines[cursor:start])
        base_lines.extend(old_lines)
        cursor = start + new_count

    base_lines.extend(current_lines[cursor:])
    return '\n'.join(base_lines)


def _maintenance_key(rule):
    return tuple(rule['pipelines']), rule['pattern']


def _reasons_by_key(rules):
    reasons = {}
    for rule in rules:
        reasons.setdefault(_maintenance_key(rule), set()).add(rule['reason'])
    return reasons


def _merge_maintenance_rules(base_rules, pr_rules, target_rules):
    """Apply PR changes without restoring rules that the target removed."""
    base = _reasons_by_key(base_rules)
    pr = _reasons_by_key(pr_rules)
    merged = _reasons_by_key(target_rules)

    for key in base.keys() - pr.keys():
        merged.pop(key, None)
    for key, reasons in pr.items():
        if key not in base:
            merged.setdefault(key, set()).update(reasons)
        elif key in merged and reasons != base[key]:
            removed = base[key] - reasons
            added = reasons - base[key]
            merged[key] = (merged[key] - removed) | added

    # Keep PR order for matching entries, then append target-only entries.
    ordered = []
    for rule in pr_rules + target_rules:
        reasons = merged.get(_maintenance_key(rule), ())
        if rule['reason'] in reasons and rule not in ordered:
            ordered.append(rule)
    return ordered


def merge_maintenance_config(cur_config: str, main_config: str, diff_file: str,
                             output_file: str) -> None:
    """Apply the PR's semantic rule changes to the latest target snapshot."""
    with open(main_config, encoding='utf-8', errors='replace') as source:
        target_rules = parse_maintenance_config(source.read(),
                                                main_config,
                                                strict=False)
    with open(diff_file, encoding='utf-8', errors='replace') as source:
        diff = source.read()
    if not diff.strip():
        write_maintenance_entries(target_rules, output_file)
        return
    if not os.path.isfile(cur_config):
        raise ValueError(
            'Deleting or renaming the maintenance config is not allowed.')
    with open(cur_config, encoding='utf-8') as source:
        content = source.read()
    pr_rules = parse_maintenance_config(content, cur_config)
    try:
        base_content = maintenance_base_content(content, diff)
    except ValueError as error:
        print(f'WARNING: {error} Using target rules without PR changes.',
              file=sys.stderr)
        write_maintenance_entries(target_rules, output_file)
        return
    base_rules = parse_maintenance_config(base_content,
                                          f'{cur_config} (PR base)',
                                          strict=False)
    merged = _merge_maintenance_rules(base_rules, pr_rules, target_rules)
    write_maintenance_entries(merged, output_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--maintenance-config', action='store_true')
    parser.add_argument('--check-maintenance', metavar='PATH')
    parser.add_argument('--cur-waive-list',
                        required=False,
                        help='Current waive list')
    parser.add_argument('--latest-waive-list',
                        required=False,
                        help='Latest waive list')
    parser.add_argument('--diff-file',
                        required=False,
                        help='File containing diff of the waive list')
    parser.add_argument('--output-file', required=False, help='Output file')
    args = parser.parse_args(sys.argv[1:])

    if args.check_maintenance:
        try:
            with open(args.check_maintenance, encoding='utf-8') as source:
                rules = parse_maintenance_config(source.read(),
                                                 args.check_maintenance)
        except ValueError as error:
            parser.error(str(error))
        print(f'Valid maintenance configuration: {len(rules)} rules.')
        sys.exit(0)
    if not all((args.cur_waive_list, args.latest_waive_list, args.diff_file,
                args.output_file)):
        parser.error(
            'Merge mode requires current, latest, diff, and output files.')

    if args.maintenance_config:
        try:
            merge_maintenance_config(args.cur_waive_list,
                                     args.latest_waive_list, args.diff_file,
                                     args.output_file)
        except ValueError as error:
            parser.error(str(error))
    else:
        cur_list = parse_waive_txt(args.cur_waive_list)
        main_list = parse_waive_txt(args.latest_waive_list)
        _, remove_lines = get_add_and_remove_lines_from_diff_file(
            args.diff_file)
        merge_waive_list(cur_list, main_list, remove_lines, args.output_file)
