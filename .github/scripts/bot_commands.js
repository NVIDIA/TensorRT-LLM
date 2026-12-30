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

const fs = require('node:fs');
const path = require('node:path');

const COMMAND_PREFIXES = ['/bot skip --comment', '/bot reuse-pipeline'];
const SKIP_STATUS_PREFIX = 'Jenkins checks skipped';
const REUSE_STATUS_PREFIX = 'Reused the latest unedited full CI PASS';

function parseAllowedActors(workflow) {
  // Use the same allowlist as the Blossom trigger, from the trusted checkout.
  const match = workflow.match(/fromJson\('(\[[\s\S]*?\])'\),\s*github\.actor\)/);
  const actors = match && JSON.parse(match[1]);
  if (!Array.isArray(actors) || !actors.length || actors.some((actor) => typeof actor !== 'string')) {
    throw new Error('Cannot read the Blossom CI actor allowlist.');
  }
  return actors;
}

function isAllowedActor(allowedActors, login) {
  return typeof login === 'string' &&
    allowedActors.some((actor) => actor.toLowerCase() === login.toLowerCase());
}

function parseCommand(body) {
  const tokens = [];
  let token = '', quote = null, escaped = false, started = false;
  for (const char of body) {
    if (escaped) {
      token += char;
      escaped = false;
    } else if (char === '\\' && quote !== "'") {
      escaped = true;
      started = true;
    } else if (quote) {
      if (char === quote) quote = null;
      else token += char;
    } else if (char === '"' || char === "'") {
      quote = char;
      started = true;
    } else if (/\s/.test(char)) {
      if (started) tokens.push(token);
      token = '';
      started = false;
    } else {
      token += char;
      started = true;
    }
  }
  if (quote || escaped) throw new Error('Unclosed quote or trailing escape in bot command.');
  if (started) tokens.push(token);
  const prefix = tokens.shift();
  const action = tokens.shift();
  if (prefix !== '/bot' || !['skip', 'reuse-pipeline'].includes(action)) {
    throw new Error('Expected /bot skip or /bot reuse-pipeline.');
  }
  const options = {};
  while (tokens.length) {
    const argument = tokens.shift();
    const separator = argument.indexOf('=');
    const name = separator < 0 ? argument : argument.slice(0, separator);
    const value = separator < 0 ? tokens.shift() : argument.slice(separator + 1);
    const allowed = action === 'skip' ? ['--comment', '--ok-to-test-commit'] : ['--ok-to-test-commit'];
    if (!allowed.includes(name) ||
        Object.hasOwn(options, name) || value === undefined) {
      throw new Error(`Invalid or duplicate bot option: ${name}.`);
    }
    options[name] = value;
  }
  const reason = options['--comment']?.trim();
  const sha = options['--ok-to-test-commit']?.toLowerCase();
  if (action === 'skip' && !reason) throw new Error('--comment must contain a reason.');
  if (sha !== undefined && !/^[0-9a-f]{40}$/.test(sha)) {
    throw new Error('--ok-to-test-commit must be a full 40-character SHA.');
  }
  return { action, reason, sha };
}

const CI_BOT_LOGIN = 'tensorrt-cicd';
const CI_BOT_ID = 90828364;
const RESULT_HEADER = /^\[PR_Github #\d+\]\([^\r\n]+\) \[ run \] completed with state `([A-Z_]+)`\. Commit: `([0-9a-f]{7,40})`[ \t]*$/;
const L0_RESULT = /^\[\/LLM\/[^/\s]+\/L0_MergeRequest_PR pipeline #\d+([^\]\r\n]*)\]\((https:\/\/[^\s)]+)\) completed with status: '([A-Z_]+)'[ \t]*$/gm;
const CI_RESULT_COMMENT = /^\[PR_Github(?:\b|\/)[^\]\r\n]*\]\([^\r\n]+\) (?:\[ run \] completed with state\b|was \*\*force-killed\*\*)/;
const PARTIAL_RESULT = /\b(?:partly tested|partial(?:ly)? (?:tested|pass(?:ed)?)|test coverage reduced|affected stages|resource maintenance)\b/i;

function latestCiResult(comments) {
  return comments.filter((comment) =>
    comment.user?.login === CI_BOT_LOGIN && comment.user.id === CI_BOT_ID &&
    (CI_RESULT_COMMENT.test(comment.body || '') || comment.updated_at !== comment.created_at)
  ).sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at) || b.id - a.id)[0];
}

function hasNewerBotCommand(comments, currentCommentId, allowedActors) {
  if (typeof currentCommentId !== 'number') return false;
  return comments.some((comment) =>
    typeof comment.id === 'number' && comment.id > currentCommentId &&
    isAllowedActor(allowedActors, comment.user?.login) &&
    typeof comment.body === 'string' &&
    COMMAND_PREFIXES.some((prefix) => comment.body.startsWith(prefix))
  );
}

async function findReusableResult(github, issue, { currentCommentId, allowedActors, initialComments } = {}) {
  if (!Array.isArray(allowedActors)) {
    throw new TypeError('allowedActors must be an array.');
  }
  const list = () => github.paginate(github.rest.issues.listComments, { ...issue, per_page: 100 });
  const comments = initialComments ?? await list();
  if (hasNewerBotCommand(comments, currentCommentId, allowedActors)) {
    return { superseded: true };
  }
  const latest = latestCiResult(comments);
  if (!latest) throw new Error('No CI result comment from tensorrt-cicd was found.');
  if (latest.updated_at !== latest.created_at) {
    throw new Error(CI_RESULT_COMMENT.test(latest.body || '')
      ? `The latest CI result comment was edited: ${latest.html_url}`
      : `A tensorrt-cicd comment after the latest CI result was edited: ${latest.html_url}`);
  }
  const header = latest.body.split(/\r?\n/, 1)[0].match(RESULT_HEADER);
  const results = [...latest.body.matchAll(L0_RESULT)];
  if (!header || header[1] !== 'SUCCESS' || results.length !== 1 || results[0][3] !== 'SUCCESS') {
    throw new Error(`The latest CI result is not a full PASS: ${latest.html_url}`);
  }
  if (results[0][1].trim() !== '' || PARTIAL_RESULT.test(latest.body)) {
    throw new Error(`The latest CI result is partial and cannot be reused: ${latest.html_url}`);
  }
  const { node } = await github.graphql(`
    query($id: ID!) {
      node(id: $id) {
        ... on IssueComment {
          id body createdAt updatedAt lastEditedAt
          author { login ... on User { databaseId } }
        }
      }
    }
  `, { id: latest.node_id });
  if (!node || node.id !== latest.node_id || node.author?.login !== CI_BOT_LOGIN ||
      node.author.databaseId !== CI_BOT_ID || node.lastEditedAt !== null ||
      typeof node.createdAt !== 'string' || node.createdAt !== node.updatedAt ||
      node.body !== latest.body) {
    throw new Error(`The latest PASS comment was edited or its edit history could not be verified: ${latest.html_url}`);
  }
  // Do not reuse an earlier PASS if another result arrived during validation.
  const currentComments = await list();
  if (hasNewerBotCommand(currentComments, currentCommentId, allowedActors)) {
    return { superseded: true };
  }
  const current = latestCiResult(currentComments);
  if (!current || current.id !== latest.id || current.body !== node.body ||
      current.created_at !== current.updated_at) {
    throw new Error('The latest CI result changed while checking it. Send the reuse command again.');
  }
  return { ...latest, commit: header[2] };
}

async function handleCommand({ github, context, core }) {
  const workflow = fs.readFileSync(path.join(__dirname, '../workflows/blossom-ci.yml'), 'utf8');
  const allowedActors = parseAllowedActors(workflow);
  if (!isAllowedActor(allowedActors, context.actor)) {
    core.notice(`Ignoring bot command from unauthorized actor ${context.actor}.`);
    return;
  }
  const issue = { ...context.repo, issue_number: context.issue.number };
  const currentCommentId = context.payload.comment?.id;
  const existingComments = typeof currentCommentId === 'number'
    ? await github.paginate(github.rest.issues.listComments, { ...issue, per_page: 100 })
    : null;
  if (existingComments && hasNewerBotCommand(existingComments, currentCommentId, allowedActors)) {
    core.notice(`Skipping superseded bot command comment ${currentCommentId}.`);
    return;
  }
  const reject = async (message) => {
    core.setFailed(message);
    await github.rest.issues.createComment({ ...issue, body: `Cannot process bot command: ${message}` });
  };
  let command;
  try {
    command = parseCommand(context.payload.comment.body);
  } catch (error) {
    await reject(`${error.message} Put only the command in the PR comment, and quote a reason that has spaces.`);
    return;
  }
  const { data: pr } = await github.rest.pulls.get({ ...context.repo, pull_number: context.issue.number });
  if (pr.state !== 'open') {
    await reject('The pull request is not open.');
    return;
  }
  const sha = pr.head.sha;
  const trustedAuthor = pr.author_association === 'MEMBER' || isAllowedActor(allowedActors, pr.user?.login);
  if (!trustedAuthor && command.sha === undefined) {
    await reject('This PR requires --ok-to-test-commit <full PR head SHA>.');
    return;
  }
  if (command.sha !== undefined && command.sha !== sha.toLowerCase()) {
    await reject('The reviewed commit is not the latest PR head. Review it and send the command again.');
    return;
  }
  const runUrl = `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}/actions/runs/${context.runId}`;
  const status = (state, description, target = runUrl) => github.rest.repos.createCommitStatus({
    ...context.repo, sha, context: 'blossom-ci', state, description, target_url: target,
  });
  let source;
  if (command.action === 'reuse-pipeline') {
    try {
      source = await findReusableResult(github, issue, {
        currentCommentId,
        allowedActors,
        initialComments: existingComments,
      });
    } catch (error) {
      core.setFailed(error.message);
      await github.rest.issues.createComment({
        ...issue,
        body: `Cannot reuse CI: ${error.message} The \`blossom-ci\` status was not changed.`,
      });
      return;
    }
    if (source?.superseded) {
      core.notice(`Skipping superseded reuse command ${currentCommentId}.`);
      return;
    }
  }
  await status('success', source ? `${REUSE_STATUS_PREFIX} (${source.commit})` :
    `${SKIP_STATUS_PREFIX}; GitHub Actions checks run independently`, source?.html_url ?? runUrl);
  await github.rest.issues.createComment({
    ...issue,
    body: source
      ? `Reusing the full CI PASS of commit \`${source.commit}\` in [this result comment](${source.html_url}) for commit \`${sha}\`.\n\n` +
        'No new Jenkins job started. GitHub Actions checks run independently. ' +
        'This command does not stop running Jenkins jobs. ' +
        'A running Jenkins job for this commit posts its comment for reference without replacing this status.'
      : `Jenkins checks skipped for commit \`${sha}\` by @${context.actor}.\n\n` +
        `Reason: ${command.reason}\n\n` +
        'GitHub Actions checks run independently. This command does not stop running Jenkins jobs. ' +
        'A running Jenkins job for this commit posts its comment for reference without replacing this status.',
  });
}

module.exports = {
  COMMAND_PREFIXES,
  SKIP_STATUS_PREFIX,
  REUSE_STATUS_PREFIX,
  handleCommand,
  parseAllowedActors,
  parseCommand,
};
