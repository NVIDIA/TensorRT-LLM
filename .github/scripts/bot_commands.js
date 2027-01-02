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

const COMMAND_PREFIXES = ['/bot skip --comment'];
const SKIP_STATUS_PREFIX = 'Jenkins checks skipped';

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
  if (prefix !== '/bot' || action !== 'skip') {
    throw new Error('Expected /bot skip.');
  }
  const options = {};
  const allowed = ['--comment', '--ok-to-test-commit'];
  while (tokens.length) {
    const argument = tokens.shift();
    const separator = argument.indexOf('=');
    const name = separator < 0 ? argument : argument.slice(0, separator);
    const value = separator < 0 ? tokens.shift() : argument.slice(separator + 1);
    if (!allowed.includes(name) ||
        Object.hasOwn(options, name) || value === undefined) {
      throw new Error(`Invalid or duplicate bot option: ${name}.`);
    }
    options[name] = value;
  }
  const reason = options['--comment']?.trim();
  const sha = options['--ok-to-test-commit']?.toLowerCase();
  if (!reason) throw new Error('--comment must contain a reason.');
  if (sha !== undefined && !/^[0-9a-f]{40}$/.test(sha)) {
    throw new Error('--ok-to-test-commit must be a full 40-character SHA.');
  }
  return { action, reason, sha };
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
  await github.rest.repos.createCommitStatus({
    ...context.repo,
    sha,
    context: 'blossom-ci',
    state: 'success',
    description: `${SKIP_STATUS_PREFIX}; GitHub Actions checks run independently`,
    target_url: runUrl,
  });
  await github.rest.issues.createComment({
    ...issue,
    body: `Jenkins checks skipped for commit \`${sha}\` by @${context.actor}.\n\n` +
      `Reason: ${command.reason}\n\n` +
      'GitHub Actions checks run independently. This command does not stop running Jenkins jobs. ' +
      'A running Jenkins job for this commit posts its comment for reference without replacing this status.',
  });
}

module.exports = {
  COMMAND_PREFIXES,
  SKIP_STATUS_PREFIX,
  handleCommand,
  parseAllowedActors,
  parseCommand,
};
