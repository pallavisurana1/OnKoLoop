import { parseStudy } from "./model"

self.onmessage = async (event: MessageEvent<File>) => {
  try {
    const file = event.data
    self.postMessage({ study: parseStudy(await file.text(), file.name) })
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : "Unable to read results." })
  }
}
