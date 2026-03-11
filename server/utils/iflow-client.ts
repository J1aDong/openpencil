import { spawn } from 'node:child_process'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

interface IFlowExecOptions {
  model?: string
  systemPrompt?: string
  timeoutMs?: number
  /** Paths to temporary image files to reference in the prompt */
  imageFiles?: string[]
  thinkingMode?: 'adaptive' | 'disabled' | 'enabled'
  thinkingBudgetTokens?: number
  effort?: string
}

interface IFlowCliResult {
  text?: string
  error?: string
}

const DEFAULT_IFLOW_TIMEOUT_MS = 15 * 60 * 1000

/**
 * Allowlist-based env filter for iFlow CLI subprocess.
 * Only passes through safe system vars and iFlow-specific prefixes.
 */
const IFLOW_ENV_ALLOWLIST = new Set([
  'PATH', 'HOME', 'TERM', 'LANG', 'SHELL', 'TMPDIR',
  // Windows-essential vars
  'SYSTEMROOT', 'COMSPEC', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA',
  'PATHEXT', 'SYSTEMDRIVE', 'TEMP', 'TMP', 'HOMEDRIVE', 'HOMEPATH',
])

function ensureDirKey(env: Record<string, string | undefined>, key: string, defaultValue: string): void {
  if (!env[key] || String(env[key]).trim().length === 0) {
    env[key] = defaultValue
  }
}

export function filterIFlowEnv(
  env: Record<string, string | undefined>,
): Record<string, string | undefined> {
  const result: Record<string, string | undefined> = {}
  for (const [k, v] of Object.entries(env)) {
    if (IFLOW_ENV_ALLOWLIST.has(k) || k.startsWith('IFLOW_') || k.startsWith('ANTHROPIC_') || k.startsWith('OPENAI_')) {
      result[k] = v
    }
  }
  // iFlow may attempt to write history/config under $HOME. When OpenPencil is
  // started in certain sandboxed environments (or with a restricted $HOME),
  // those writes can fail and prevent any model call from working.
  //
  // If HOME is missing or points to a non-writable location, route iFlow
  // to a dedicated temp home.
  ensureDirKey(result, 'HOME', join(tmpdir(), 'openpencil-home'))
  ensureDirKey(result, 'IFLOW_CONFIG_DIR', join(tmpdir(), 'openpencil-iflow-config'))
  return result
}

export async function runIFlowExec(
  userPrompt: string,
  options: IFlowExecOptions = {},
): Promise<IFlowCliResult> {
  const prompt = buildPrompt(options.systemPrompt, userPrompt, options.imageFiles)

  const args = ['--prompt', prompt]

  if (options.model) {
    args.push('--model', options.model)
  }

  // iFlow CLI (as of v0.5.x) exposes a boolean `--thinking` flag.
  // Our app uses a richer thinking config (mode/budget/effort) shared across
  // multiple providers. Map what we can, and ignore unsupported options.
  if (options.thinkingMode === 'enabled') {
    args.push('--thinking')
  }

  try {
    const runResult = await executeIFlowCommand(
      args,
      options.timeoutMs ?? DEFAULT_IFLOW_TIMEOUT_MS,
    )

    const normalizedText = runResult.text.trim()

    if (normalizedText) {
      return { text: normalizedText }
    }

    if (runResult.errors.length > 0) {
      return { error: runResult.errors.join('; ') }
    }

    return { error: 'iFlow returned no output.' }
  } catch (error) {
    return { error: error instanceof Error ? error.message : 'iFlow execution failed' }
  }
}

function buildPrompt(systemPrompt: string | undefined, userPrompt: string, imageFiles?: string[]): string {
  const userText = userPrompt.trim()
  const imageSection = imageFiles && imageFiles.length > 0
    ? '\n' + imageFiles.map((f) => `[Attached image: ${f} — read this file to see the image]`).join('\n')
    : ''

  if (!systemPrompt?.trim()) {
    return userText + imageSection
  }

  return [
    'SYSTEM INSTRUCTIONS:',
    systemPrompt.trim(),
    '',
    'USER REQUEST:',
    userText + imageSection,
  ].join('\n')
}

async function executeIFlowCommand(
  args: string[],
  timeoutMs: number,
): Promise<{ text: string; errors: string[] }> {
  return await new Promise((resolve, reject) => {
    const child = spawn('iflow', args, {
      env: filterIFlowEnv(process.env as Record<string, string | undefined>),
      stdio: ['ignore', 'pipe', 'pipe'],
      // On Windows, npm-installed CLIs are .cmd scripts — need shell to resolve them
      ...(process.platform === 'win32' && { shell: true }),
    })

    let stdoutBuffer = ''
    let stderrBuffer = ''
    let textAccumulator = ''
    const errors: string[] = []

    const timer = setTimeout(() => {
      child.kill('SIGTERM')
      reject(new Error(`iFlow request timed out after ${Math.round(timeoutMs / 1000)}s.`))
    }, timeoutMs)

    child.stdout.on('data', (chunk: Buffer) => {
      const text = chunk.toString('utf-8')
      stdoutBuffer += text
      textAccumulator += text
    })

    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuffer += chunk.toString('utf-8')
    })

    child.on('error', (err) => {
      clearTimeout(timer)
      reject(err)
    })

    child.on('close', (code) => {
      clearTimeout(timer)

      if (code === 0) {
        resolve({ text: textAccumulator, errors })
        return
      }

      const stderrError = extractIFlowCliError(stderrBuffer)
      const fallback = errors[errors.length - 1]
      reject(
        new Error(
          stderrError
            || fallback
            || `iFlow exited with code ${code ?? 'unknown'}.`,
        ),
      )
    })
  })
}

function extractIFlowCliError(stderr: string): string | null {
  const trimmed = stderr.trim()
  if (!trimmed) return null

  const lines = trimmed.split('\n').map((line) => line.trim()).filter(Boolean)
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]
    if (line.toLowerCase().startsWith('error:')) {
      return line.replace(/^error:\s*/i, '').trim()
    }
  }

  return lines[lines.length - 1] ?? null
}
