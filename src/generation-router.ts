import type { AcpSessionStore } from "./acp/session-store"

type GenerationEntry = {
  readonly directory: string
  readonly stores: ReadonlyMap<string, AcpSessionStore>
}

const generations = new Map<string, GenerationEntry>()

export function registerGeneration(
  generationId: string,
  storesByProviderId: ReadonlyMap<string, AcpSessionStore>,
  directory = "",
): void {
  generations.set(generationId, { directory, stores: storesByProviderId })
}

export function resolveGenerationStore(
  generationId: string | undefined,
  providerId: string,
): AcpSessionStore | undefined {
  if (generationId === undefined || generationId.length === 0) return undefined
  return generations.get(generationId)?.stores.get(providerId)
}

export function resolveLatestStore(directory: string | undefined, providerId: string): AcpSessionStore | undefined {
  let matched: AcpSessionStore | undefined
  for (const entry of generations.values()) {
    if (directory !== undefined && entry.directory !== directory) continue
    const store = entry.stores.get(providerId)
    if (store && !store.isClosed()) {
      matched = store
    }
  }
  return matched
}

export function retireGeneration(generationId: string, storesByProviderId: ReadonlyMap<string, AcpSessionStore>): void {
  if (generations.get(generationId)?.stores === storesByProviderId) {
    generations.delete(generationId)
  }
}
