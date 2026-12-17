import type { AnalysisResponse, SystemInfo } from './types'

export class ApiError extends Error {}

export async function analyzeImage(file: File, signal?: AbortSignal): Promise<AnalysisResponse> {
  const body = new FormData()
  body.append('image', file, file.name)
  let response: Response
  try {
    response = await fetch('/api/analyze', { method: 'POST', body, signal })
  } catch (err) {
    if ((err as Error).name === 'AbortError') throw err
    throw new ApiError('Le service d’analyse est injoignable. Vérifiez que le serveur est démarré.')
  }
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const message = payload?.error?.message ?? `Erreur du serveur (HTTP ${response.status}).`
    throw new ApiError(message)
  }
  return payload as AnalysisResponse
}

export async function fetchHealth(): Promise<boolean> {
  try {
    const response = await fetch('/api/health')
    return response.ok
  } catch {
    return false
  }
}

export async function fetchSystem(): Promise<SystemInfo | null> {
  try {
    const response = await fetch('/api/system')
    return response.ok ? ((await response.json()) as SystemInfo) : null
  } catch {
    return null
  }
}
