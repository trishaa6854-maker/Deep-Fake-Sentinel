let currentFile: File | null = null

export function setUploadedFile(f: File | null) {
  currentFile = f
}

export function getUploadedFile() {
  return currentFile
}