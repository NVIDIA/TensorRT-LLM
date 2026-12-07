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
const { handleCommand, parseAllowedActors, parseCommand } = require('./bot_commands.js');
const workflow = fs.readFileSync(path.join(__dirname, '../workflows/blossom-ci.yml'), 'utf8');
const head = 'a'.repeat(40);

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
]) test(`reject malformed command: ${body}`, () => assert.throws(() => parseCommand(body)));

test('missing or invalid authorization configuration fails closed', () => {
  assert.throws(() => parseAllowedActors(''));
  assert.throws(() => parseAllowedActors("fromJson('[]'), github.actor)"));
  assert.throws(() => parseAllowedActors("fromJson('[42]'), github.actor)"));
});

function fixture({ actor, association = 'MEMBER', state = 'open',
                   body = '/bot skip --comment "Docs only"', statusError = false } = {}) {
  const calls = { pulls: [], statuses: [], comments: [], failures: [], notices: [] };
  const context = {
    actor: actor ?? parseAllowedActors(workflow)[0],
    repo: { owner: 'NVIDIA', repo: 'TensorRT-LLM' }, issue: { number: 123 },
    sha: 'b'.repeat(40), serverUrl: 'https://github.com', runId: 456,
    payload: { comment: { body } },
  };
  const github = { rest: {
    pulls: { get: async (params) => {
      calls.pulls.push(params);
      return { data: { state, author_association: association, head: { sha: head } } };
    } },
    repos: { createCommitStatus: async (params) => {
      if (statusError) throw new Error('API unavailable');
      calls.statuses.push(params);
    } },
    issues: { createComment: async (params) => calls.comments.push(params) },
  } };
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
    description: 'Jenkins checks skipped; GitHub Actions checks run independently',
    target_url: 'https://github.com/NVIDIA/TensorRT-LLM/actions/runs/456',
  });
  assert.equal(calls.comments.length, 1);
  assert.match(calls.comments[0].body, /Reason: Docs only/);
});

test('unauthorized actor cannot read PR or mutate comments/statuses', async () => {
  const { calls, args } = fixture({ actor: 'not-in-the-allowlist' });
  await handleCommand(args);
  assert.equal(calls.notices.length, 1);
  assert.deepEqual([calls.pulls, calls.statuses, calls.comments], [[], [], []]);
});

for (const options of [
  { association: 'CONTRIBUTOR' },
  { association: 'MEMBER', body: `/bot skip --comment docs --ok-to-test-commit ${'c'.repeat(40)}` },
  { association: 'CONTRIBUTOR', body: `/bot skip --comment docs --ok-to-test-commit ${'c'.repeat(40)}` },
  { state: 'closed' },
  { body: '/bot skip --comment ""' },
]) test(`invalid skip never writes success: ${JSON.stringify(options)}`, async () => {
  const { calls, args } = fixture(options);
  await handleCommand(args);
  assert.equal(calls.statuses.length, 0);
  assert.equal(calls.failures.length, 1);
  assert.match(calls.comments[0].body, /^Cannot process/);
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

test('routing sends skip/reuse only to GHA and keeps run/kill in Blossom', () => {
  const start = workflow.indexOf('    if: |');
  const filter = workflow.slice(start, workflow.indexOf('    steps:', start));
  assert.doesNotMatch(filter, /\/bot skip/);
  assert.doesNotMatch(filter, /\/bot reuse-pipeline/);
  for (const action of ['run', 'kill']) assert.ok(filter.includes(`/bot ${action}`));
  const bot = fs.readFileSync(path.join(__dirname, '../workflows/bot-command.yml'), 'utf8');
  const skip = bot.slice(bot.indexOf('  Bot-command-ci:'), bot.indexOf('  Bot-command-leading-whitespace:'));
  assert.match(skip, /github\.event\.sender\.type != 'Bot'/);
  assert.match(skip, /concurrency:\s*\n\s*group: bot-command-ci-\$\{\{ github\.event\.issue\.number \}\}\s*\n\s*cancel-in-progress: false/);
  assert.match(skip, /ref: \$\{\{ github\.sha \}\}/);
  assert.doesNotMatch(skip, /pull_request\.head/);
  assert.match(skip, /require\('\.\/\.github\/scripts\/bot_commands\.js'\)/);
});

function ciComment(id, { status = 'SUCCESS', wrapper = 'SUCCESS', partial = false,
                         updated = false, body, user } = {}) {
  const created = new Date(Date.UTC(2026, 0, 1, 0, 0, id)).toISOString();
  return {
    id, node_id: `comment-${id}`, user: user ?? { login: 'tensorrt-cicd', id: 90828364 },
    created_at: created, updated_at: updated ? '2026-02-01T00:00:00.000Z' : created,
    html_url: `https://github.com/NVIDIA/TensorRT-LLM/pull/123#issuecomment-${id}`,
    // Format observed on PR #22447; the wrapper and L0 verdicts are separate.
    body: body ?? `[PR_Github #10](https://nv/trt-llm-cicd/job/helpers/job/PR_Github/10/) ` +
      `[ run ] completed with state \`${wrapper}\`. Commit: \`aaaaaaa\` \n` +
      `[/LLM/main/L0_MergeRequest_PR pipeline #20${partial ? ' `(Partly Tested)`' : ''}]` +
      `(https://nv/trt-llm-cicd/job/main/job/L0_MergeRequest_PR/20/) completed with status: '${status}'\n`,
  };
}

function reuseFixture({ comments = [ciComment(1)], metadata = {}, afterComments,
                        graphqlError = false, ...options } = {}) {
  const f = fixture({ ...options, body: options.body ?? '/bot reuse-pipeline' });
  f.calls.lists = 0;
  f.calls.graphql = 0;
  const issues = f.args.github.rest.issues;
  issues.listComments = () => { throw new Error('Use pagination'); };
  f.args.github.paginate = async (method, params) => {
    assert.equal(method, issues.listComments);
    assert.equal(params.per_page, 100);
    f.calls.lists++;
    return f.calls.lists === 1 ? comments : (afterComments ?? comments);
  };
  f.args.github.graphql = async (query, { id }) => {
    f.calls.graphql++;
    assert.match(query, /lastEditedAt/);
    if (graphqlError) throw new Error('GraphQL unavailable');
    const c = comments.find((comment) => comment.node_id === id);
    return { node: {
      id, body: c.body, createdAt: c.created_at, updatedAt: c.updated_at,
      lastEditedAt: null, author: { login: 'tensorrt-cicd', databaseId: 90828364 }, ...metadata,
    } };
  };
  return f;
}

test('reuse accepts a full unedited SUCCESS and links its source on current head', async () => {
  const { calls, args } = reuseFixture();
  await handleCommand(args);
  assert.deepEqual(calls.failures, []);
  assert.deepEqual(calls.statuses.map((s) => s.state), ['pending', 'success']);
  assert.equal(calls.statuses[1].sha, head);
  assert.equal(calls.statuses[1].target_url, ciComment(1).html_url);
  assert.match(calls.comments[0].body, /Reusing the full CI PASS/);
  assert.equal(calls.graphql, 1);
  assert.equal(calls.lists, 2);
});

test('maintenance-reduced SUCCESS blocks reuse of an older full PASS', async () => {
  const reduced = ciComment(2);
  reduced.body += '\n⚠️ **Resource Maintenance — Test Coverage Reduced:**\n\n' +
    '<b>Affected stages:</b><br/>GB200-4_GPUs-PyTorch-1\n';
  const { calls, args } = reuseFixture({ comments: [ciComment(1), reduced] });
  await handleCommand(args);
  assert.equal(calls.failures.length, 1);
  assert.match(calls.failures[0], /partial and cannot be reused/);
  assert.ok(calls.failures[0].includes(reduced.html_url));
  assert.deepEqual(calls.statuses.map((s) => s.state), ['pending', 'failure']);
  assert.equal(calls.graphql, 0);
  assert.equal(calls.comments.length, 1);
  assert.match(calls.comments[0].body, /^Cannot reuse CI:/);
});

for (const [name, options] of [
  ['no CI result', { comments: [] }],
  ['wrapper SUCCESS does not mask L0 FAILURE', { comments: [ciComment(1, { status: 'FAILURE' })] }],
  ['wrapper failure is not a full pass', { comments: [ciComment(1, { wrapper: 'FAILURE' })] }],
  ['latest failure blocks older PASS', { comments: [ciComment(1), ciComment(2, { status: 'FAILURE' })] }],
  ['latest partial blocks older PASS', { comments: [ciComment(2, { partial: true }), ciComment(1)] }],
  ['latest abort blocks older PASS', { comments: [ciComment(1), ciComment(2, { wrapper: 'ABORTED',
    body: ciComment(2, { wrapper: 'ABORTED' }).body.split('\n')[0] })] }],
  ['edited PASS blocks older PASS', { comments: [ciComment(1), ciComment(2, { updated: true })] }],
  ['same-second edit is caught by lastEditedAt', { metadata: { lastEditedAt: ciComment(1).created_at } }],
  ['missing edit metadata is rejected', { metadata: { lastEditedAt: undefined } }],
  ['missing author identity is rejected', { metadata: { author: null } }],
  ['GraphQL failure cannot grant reuse', { graphqlError: true }],
  ['new result during validation blocks reuse', { afterComments: [ciComment(1), ciComment(2, { status: 'FAILURE' })] }],
  ['edit during validation blocks reuse', { afterComments: [ciComment(1, { updated: true })] }],
]) test(`reuse fails closed: ${name}`, async () => {
  const { calls, args } = reuseFixture(options);
  await handleCommand(args);
  assert.equal(calls.failures.length, 1);
  assert.deepEqual(calls.statuses.map((s) => s.state), ['pending', 'failure']);
  assert.match(calls.comments[0].body, /^Cannot reuse CI:/);
});

test('later trigger, skip and GHA reuse comments are not new CI results', async () => {
  const { calls, args } = reuseFixture({ comments: [ciComment(1),
    ciComment(2, { body: '[PR_Github #11](https://jenkins.example/11/) [ run ] triggered by Bot.' }),
    ciComment(3, { body: ciComment(3).body.replace('[ run ]', '[ skip ]') }),
    ciComment(4, { user: { login: 'github-actions[bot]', id: 1 } }),
    ciComment(5, { user: { login: 'tensorrt-cicd', id: 2 } }),
  ] });
  await handleCommand(args);
  assert.equal(calls.statuses.at(-1).state, 'success');
  assert.equal(calls.statuses.at(-1).target_url, ciComment(1).html_url);
});

test('reuse preserves external-author SHA checks', async () => {
  for (const sha of [undefined, 'c'.repeat(40), head]) {
    const { calls, args } = reuseFixture({ association: 'CONTRIBUTOR',
      body: `/bot reuse-pipeline${sha ? ` --ok-to-test-commit ${sha}` : ''}` });
    await handleCommand(args);
    assert.equal(calls.statuses.at(-1)?.state, sha === head ? 'success' : undefined);
  }
});

test('reuse rejects unrelated flags and quoted copies of a PASS', async () => {
  assert.throws(() => parseCommand('/bot reuse-pipeline --comment docs'));
  const { calls, args } = reuseFixture({ comments: [ciComment(1, { body: '> ' + ciComment(1).body })] });
  await handleCommand(args);
  assert.equal(calls.statuses.at(-1).state, 'failure');
});

test('force-killed build blocks reuse of an older PASS, while remote kill request does not', async () => {
  const killed = ciComment(2, {
    body: '[PR_Github/123 #11](https://nv/trt-llm-cicd/job/helpers/job/PR_Github/11/) ' +
      'was **force-killed** by a newer pipeline run.\n' +
      '<a href="https://nv/trt-llm-cicd/job/main/job/L0_MergeRequest_PR/21/">L0</a> completed with status: ABORTED\n',
  });
  const blocked = reuseFixture({ comments: [ciComment(1), killed] });
  await handleCommand(blocked.args);
  assert.equal(blocked.calls.failures.length, 1);
  assert.deepEqual(blocked.calls.statuses.map((s) => s.state), ['pending', 'failure']);
  assert.equal(blocked.calls.graphql, 0);

  const remoteReq = ciComment(2, {
    body: '[PR_Github/123 #11](https://prod.blsm.nvidia.com/11/) on `llm-github-1` remained active ' +
      'through the 360-second grace period; a newer pipeline run is issuing a **force-kill request**.\n',
  });
  const allowed = reuseFixture({ comments: [ciComment(1), remoteReq] });
  await handleCommand(allowed.args);
  assert.deepEqual(allowed.calls.failures, []);
  assert.equal(allowed.calls.statuses.at(-1).state, 'success');
});

test('superseded reuse command does not overwrite status after a newer authorized skip arrives', async () => {
  const actor = parseAllowedActors(workflow)[0];
  const newerSkip = { id: 10, user: { login: actor }, body: '/bot skip --comment "docs only"' };
  const f = reuseFixture({ comments: [], afterComments: [newerSkip] });
  f.args.context.payload.comment.id = 5;
  // Simulate newer skip arriving after reuse started pending and before reuse fails.
  let calls = 0;
  f.args.github.paginate = async () => (++calls <= 2 ? [] : [newerSkip]);
  await handleCommand(f.args);
  assert.deepEqual(f.calls.failures, []);
  assert.deepEqual(f.calls.statuses.map((s) => s.state), ['pending']);
  assert.deepEqual(f.calls.comments, []);
  assert.equal(f.calls.notices.length, 1);

  // Also test when a newer command already existed before handleCommand even wrote pending.
  const pre = reuseFixture({ comments: [newerSkip] });
  pre.args.context.payload.comment.id = 5;
  await handleCommand(pre.args);
  assert.deepEqual(pre.calls.statuses, []);
  assert.deepEqual(pre.calls.comments, []);
  assert.equal(pre.calls.notices.length, 1);
});
