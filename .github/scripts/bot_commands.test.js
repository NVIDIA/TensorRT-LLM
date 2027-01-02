// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const {
  COMMAND_PREFIXES,
  SKIP_STATUS_PREFIX,
  handleCommand,
  parseAllowedActors,
  parseCommand,
} = require('./bot_commands.js');
const workflow = fs.readFileSync(path.join(__dirname, '../workflows/blossom-ci.yml'), 'utf8');
const head = 'a'.repeat(40);

function swapCase(value) {
  return [...value].map((ch) => (ch === ch.toLowerCase() ? ch.toUpperCase() : ch.toLowerCase())).join('');
}

test('quoted reasons, escapes and SHA options remain data', () => {
  for (const body of [
    '/bot skip --comment "Docs only"',
    "/bot skip --comment 'Docs only'",
    '/bot skip --comment Docs\\ only',
    '/bot skip --comment="Docs only"',
  ]) assert.deepEqual(parseCommand(body), { action: 'skip', reason: 'Docs only', sha: undefined });
  assert.deepEqual(parseCommand(`/bot skip --comment docs --ok-to-test-commit ${head.toUpperCase()}`),
    { action: 'skip', reason: 'docs', sha: head });
  assert.equal(parseCommand('/bot skip --comment "$(touch /tmp/not-a-command)"').reason,
    '$(touch /tmp/not-a-command)');
});

for (const body of [
  '/bot skip', '/bot skipper --comment docs', '/bot skip --comment',
  '/bot skip --comment ""', '/bot skip --comment "unterminated',
  '/bot skip --comment docs\\', '/bot skip --comment docs --comment again',
  '/bot skip --comment docs --unknown', '/bot skip --comment docs extra',
  '/bot skip --comment docs --ok-to-test-commit abc',
  '/bot reuse-pipeline',
]) test(`reject malformed command: ${body}`, () => assert.throws(() => parseCommand(body)));

test('missing or invalid authorization configuration fails closed', () => {
  assert.throws(() => parseAllowedActors(''));
  assert.throws(() => parseAllowedActors("fromJson('[]'), github.actor)"));
  assert.throws(() => parseAllowedActors("fromJson('[42]'), github.actor)"));
});

function fixture({ actor, association = 'MEMBER', user = { login: 'external-author' }, state = 'open',
                   body = '/bot skip --comment "Docs only"', commentId = 100,
                   comments = [], statusError = false } = {}) {
  const resolvedActor = actor ?? parseAllowedActors(workflow)[0];
  const calls = { pulls: [], statuses: [], comments: [], failures: [], notices: [], lists: 0 };
  const commandComment = { id: commentId, user: { login: resolvedActor }, body };
  const listing = comments.some((c) => c.id === commentId) ? comments : [...comments, commandComment];
  const context = {
    actor: resolvedActor,
    repo: { owner: 'NVIDIA', repo: 'TensorRT-LLM' }, issue: { number: 123 },
    sha: 'b'.repeat(40), serverUrl: 'https://github.com', runId: 456,
    payload: { comment: { id: commentId, body } },
  };
  const issues = {
    createComment: async (params) => calls.comments.push(params),
    listComments: () => { throw new Error('Use pagination'); },
  };
  const github = {
    paginate: async (method, params) => {
      assert.equal(method, issues.listComments);
      assert.equal(params.per_page, 100);
      calls.lists++;
      return listing;
    },
    rest: {
      pulls: { get: async (params) => {
        calls.pulls.push(params);
        return { data: { state, author_association: association, user, head: { sha: head } } };
      } },
      repos: { createCommitStatus: async (params) => {
        if (statusError) throw new Error('API unavailable');
        calls.statuses.push(params);
      } },
      issues,
    },
  };
  const core = {
    setFailed: (message) => calls.failures.push(message),
    notice: (message) => calls.notices.push(message),
  };
  return { calls, args: { github, context, core } };
}

test('authorized skip writes success to PR head, not the workflow commit', async () => {
  const { calls, args } = fixture();
  await handleCommand(args);
  assert.deepEqual(calls.failures, []);
  assert.equal(calls.statuses.length, 1);
  assert.deepEqual(calls.statuses[0], {
    ...args.context.repo, sha: head, context: 'blossom-ci', state: 'success',
    description: `${SKIP_STATUS_PREFIX}; GitHub Actions checks run independently`,
    target_url: 'https://github.com/NVIDIA/TensorRT-LLM/actions/runs/456',
  });
  assert.equal(calls.comments.length, 1);
  assert.match(calls.comments[0].body, /Reason: Docs only/);
});

test('actor allowlist matching is case-insensitive', async () => {
  const listed = parseAllowedActors(workflow)[0];
  const { calls, args } = fixture({ actor: swapCase(listed) });
  await handleCommand(args);
  assert.deepEqual(calls.failures, []);
  assert.equal(calls.statuses.length, 1);
  assert.equal(calls.statuses[0].state, 'success');
});

test('unauthorized actor cannot read PR or mutate comments/statuses', async () => {
  const { calls, args } = fixture({ actor: 'not-in-the-allowlist' });
  await handleCommand(args);
  assert.equal(calls.notices.length, 1);
  assert.deepEqual([calls.pulls, calls.statuses, calls.comments], [[], [], []]);
  assert.equal(calls.lists, 0);
});

for (const options of [
  { association: 'CONTRIBUTOR' },
  { association: 'CONTRIBUTOR', user: null },
  { association: 'MEMBER', body: `/bot skip --comment docs --ok-to-test-commit ${'c'.repeat(40)}` },
  { association: 'CONTRIBUTOR', body: `/bot skip --comment docs --ok-to-test-commit ${'c'.repeat(40)}` },
  { state: 'closed' },
]) test(`invalid skip never writes success: ${JSON.stringify(options)}`, async () => {
  const { calls, args } = fixture(options);
  await handleCommand(args);
  assert.equal(calls.statuses.length, 0);
  assert.equal(calls.failures.length, 1);
  assert.match(calls.comments[0].body, /^Cannot process/);
});

test('allowlisted PR author does not require reviewed SHA even without public org membership', async () => {
  const listed = parseAllowedActors(workflow)[0];
  const { calls, args } = fixture({ association: 'COLLABORATOR', user: { login: swapCase(listed) } });
  await handleCommand(args);
  assert.deepEqual(calls.failures, []);
  assert.equal(calls.statuses.length, 1);
  assert.equal(calls.statuses[0].state, 'success');
});

test('trailing line in command comment fails with a formatting hint', async () => {
  const { calls, args } = fixture({ body: '/bot skip --comment "docs"\nThanks!' });
  await handleCommand(args);
  assert.equal(calls.statuses.length, 0);
  assert.equal(calls.failures.length, 1);
  assert.match(calls.comments[0].body, /Put only the command in the PR comment, and quote a reason that has spaces\./);
});

test('external PR author requires the reviewed current SHA', async () => {
  const { calls, args } = fixture({ association: 'CONTRIBUTOR',
    body: `/bot skip --comment docs --ok-to-test-commit ${head}` });
  await handleCommand(args);
  assert.deepEqual(calls.failures, []);
  assert.equal(calls.statuses[0].sha, head);
});

test('status API failure cannot produce a successful skip confirmation', async () => {
  const { calls, args } = fixture({ statusError: true });
  await assert.rejects(handleCommand(args), /API unavailable/);
  assert.deepEqual(calls.comments, []);
});

test('routing sends skip only to GHA, keeps reuse-pipeline on Blossom, enforces run_attempt and queue, and guards l0-test.yml', () => {
  const start = workflow.indexOf('    if: |');
  const filter = workflow.slice(start, workflow.indexOf('    steps:', start));
  assert.doesNotMatch(filter, /\/bot skip/);
  for (const action of ['run', 'reuse-pipeline', 'kill']) assert.ok(filter.includes(`/bot ${action}`));

  const bot = fs.readFileSync(path.join(__dirname, '../workflows/bot-command.yml'), 'utf8');
  const checkJob = bot.slice(bot.indexOf('  Bot-command-check:'), bot.indexOf('  Bot-command-ci:'));
  const ciJob = bot.slice(bot.indexOf('  Bot-command-ci:'), bot.indexOf('  Bot-command-leading-whitespace:'));

  const extractPrefixes = (section) =>
    [...section.matchAll(/startsWith\(github\.event\.comment\.body,\s*'([^']+)'\)/g)].map((m) => m[1]);
  assert.deepEqual(extractPrefixes(ciJob), COMMAND_PREFIXES);
  const checkExcluded = extractPrefixes(checkJob).filter((prefix) => prefix !== '/bot');
  assert.deepEqual(checkExcluded, ['/bot run', ...COMMAND_PREFIXES, '/bot reuse-pipeline', '/bot kill']);

  assert.match(ciJob, /github\.run_attempt == 1/);
  assert.match(ciJob, /github\.event\.sender\.type != 'Bot'/);
  const concurrencyBlock = ciJob.match(/^    concurrency:\n(?:      [^\n]*\n)*/m)?.[0];
  assert.equal(
    concurrencyBlock,
    '    concurrency:\n' +
    '      group: bot-command-ci-${{ github.event.issue.number }}\n' +
    '      cancel-in-progress: false\n' +
    '      queue: max\n',
  );
  assert.match(ciJob, /ref: \$\{\{ github\.sha \}\}/);
  assert.doesNotMatch(ciJob, /pull_request\.head/);
  assert.match(ciJob, /require\('\.\/\.github\/scripts\/bot_commands\.js'\)/);

  const l0 = fs.readFileSync(path.join(__dirname, '../workflows/l0-test.yml'), 'utf8');
  const statusWrites = [...l0.matchAll(/createCommitStatus\(/g)].length;
  assert.ok(statusWrites > 0);
  assert.equal([...l0.matchAll(/getCombinedStatusForRef\(/g)].length, statusWrites);
  assert.equal([...l0.matchAll(new RegExp(SKIP_STATUS_PREFIX, 'g'))].length, statusWrites);
});

test('superseded checks honor ordering, allowlist case, null users, and exit before pulls.get', async () => {
  const listed = parseAllowedActors(workflow)[0];
  const newerSkip = { id: 200, user: { login: swapCase(listed) }, body: '/bot skip --comment "docs only"' };
  const newerMalformedSkip = { id: 202, user: { login: listed }, body: '/bot skip --comment ""' };
  const olderSkip = { id: 50, user: { login: listed }, body: '/bot skip --comment "old"' };
  const outsiderSkip = { id: 203, user: { login: 'not-in-the-allowlist' }, body: '/bot skip --comment "x"' };
  const nullUserComment = { id: 204, user: null, body: '/bot skip --comment "x"' };

  // Superseded valid command exits before pulls.get and writes nothing.
  for (const newer of [newerSkip, newerMalformedSkip]) {
    const pre = fixture({ commentId: 100, comments: [newer] });
    await handleCommand(pre.args);
    assert.deepEqual(pre.calls.pulls, []);
    assert.deepEqual(pre.calls.statuses, []);
    assert.deepEqual(pre.calls.comments, []);
    assert.deepEqual(pre.calls.failures, []);
    assert.equal(pre.calls.notices.length, 1);
  }

  // Superseded malformed command posts nothing and makes no pulls.get call.
  const malformed = fixture({ commentId: 100, body: '/bot skip --comment ""', comments: [newerSkip] });
  await handleCommand(malformed.args);
  assert.deepEqual(malformed.calls.pulls, []);
  assert.deepEqual(malformed.calls.statuses, []);
  assert.deepEqual(malformed.calls.comments, []);
  assert.deepEqual(malformed.calls.failures, []);
  assert.equal(malformed.calls.notices.length, 1);

  // Older allowlisted skip, outsider skip, and null-user comment do not supersede.
  const notSuperseded = fixture({
    commentId: 100,
    comments: [olderSkip, outsiderSkip, nullUserComment],
  });
  await handleCommand(notSuperseded.args);
  assert.deepEqual(notSuperseded.calls.failures, []);
  assert.deepEqual(notSuperseded.calls.statuses.map((s) => s.state), ['success']);
});
