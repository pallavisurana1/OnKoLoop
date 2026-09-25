import { type JSX } from "solid-js"
type Props = { size?: number; strokeWidth?: number }
function icon(children: () => JSX.Element) {
  return (props: Props) => (
    <svg
      aria-hidden="true"
      width={props.size ?? 16}
      height={props.size ?? 16}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width={props.strokeWidth ?? 1.5}
      stroke-linecap="round"
      stroke-linejoin="round"
    >
      {children()}
    </svg>
  )
}
export const IconArrowRight = icon(() => (
  <>
    <path d="M4 12h16m-6-6 6 6-6 6" />
  </>
))
export const IconChevronLeft = icon(() => <path d="m15 6-6 6 6 6" />)
export const IconPlus = icon(() => <path d="M12 5v14M5 12h14" />)
export const IconX = icon(() => <path d="m6 6 12 12M6 18 18 6" />)
export const IconSearch = icon(() => (
  <>
    <circle cx="10" cy="10" r="6" />
    <path d="m15 15 5 5" />
  </>
))
export const IconFile = icon(() => <path d="M14 3H5v18h14V8l-5-5v5h5" />)
export const IconFlask = icon(() => <path d="M9 3h6m-5 0v8L4 21h16l-6-10V3M7 16h10" />)
export const IconBookOpen = icon(() => (
  <>
    <path d="M12 5v16M3 3l9 2 9-2v16l-9 2-9-2z" />
  </>
))
export const IconCheckCircle = icon(() => (
  <>
    <circle cx="12" cy="12" r="9" />
    <path d="m8 12 3 3 5-6" />
  </>
))
export const IconShield = icon(() => <path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6z" />)
