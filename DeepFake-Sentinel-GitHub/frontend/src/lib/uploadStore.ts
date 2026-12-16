let currentFile: File | null = null
let currentReport: unknown | null = null

export function setUploadedFile(f: File | null) {
  currentFile = f
}

export function getUploadedFile() {
  return currentFile
}

export function setBackendReport(report: unknown | null) {
  currentReport = report
}

export function getBackendReport() {
  return currentReport
}