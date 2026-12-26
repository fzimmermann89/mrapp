/** Element of an XML document. Attributes are dropped and namespace prefixes are removed from names. */
export interface XmlElement {
  name: string
  /** Text directly inside the element, with entities and CDATA sections resolved. */
  text: string
  children: XmlElement[]
}

const TOKEN = /<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!\[CDATA\[([\s\S]*?)\]\]>|<![^>]*>|<(\/?)([^\s<>\/]+)((?:"[^"]*"|'[^']*'|[^>"'])*?)(\/?)>|([^<]+)/g
const ENTITIES: Record<string, string> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }

function decodeEntities(text: string): string {
  return text.replace(/&(#x[0-9a-fA-F]+|#\d+|\w+);/g, (all, code: string) => {
    if (code.startsWith('#x')) return String.fromCodePoint(parseInt(code.slice(2), 16))
    if (code.startsWith('#')) return String.fromCodePoint(Number(code.slice(1)))
    return ENTITIES[code] ?? all
  })
}

/** Parse an XML document into its root element. Declarations, comments and attributes are skipped. */
export function parseXml(xml: string): XmlElement {
  const root: XmlElement = { name: '', text: '', children: [] }
  const stack = [root]
  let end = 0
  for (const match of xml.matchAll(TOKEN)) {
    const [token, cdata, closing, tag, , selfClosing, text] = match
    const top = stack.at(-1)!
    if (match.index !== end) break
    end += token.length
    if (cdata !== undefined) top.text += cdata
    else if (text !== undefined) top.text += decodeEntities(text)
    else if (tag !== undefined) {
      const name = tag.slice(tag.indexOf(':') + 1)
      if (closing) {
        if (stack.length === 1 || top.name !== name) throw new Error(`Malformed XML: unexpected </${tag}>`)
        stack.pop()
      } else {
        const element: XmlElement = { name, text: '', children: [] }
        top.children.push(element)
        if (!selfClosing) stack.push(element)
      }
    }
  }
  if (end !== xml.length || stack.length !== 1 || root.children.length !== 1) throw new Error('Malformed XML')
  return root.children[0]
}
