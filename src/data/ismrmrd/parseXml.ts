/** Element of an XML document. Attributes are dropped and namespace prefixes are removed from names. */
export interface XmlElement {
  /** Name of the element without namespace prefix. */
  name: string
  /** Text directly inside the element, with entities and CDATA sections resolved. */
  text: string
  /** Child elements in the order of the document. */
  children: XmlElement[]
}

/** A comment, processing instruction, CDATA section, declaration, tag or text of an XML document. */
const TOKEN = /<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!\[CDATA\[([\s\S]*?)\]\]>|<![^>]*>|<(\/?)([^\s<>\/]+)((?:"[^"]*"|'[^']*'|[^>"'])*?)(\/?)>|([^<]+)/g
/** The predefined entities of XML. */
const ENTITIES: Record<string, string> = { lt: '<', gt: '>', amp: '&', quot: '"', apos: "'" }

/** Replace character references and the predefined entities by their characters. */
function decodeEntities(text: string): string {
  return text.replace(/&(#x[0-9a-fA-F]+|#\d+|\w+);/g, (all, code: string) => {
    if (code.startsWith('#x')) return String.fromCodePoint(parseInt(code.slice(2), 16))
    if (code.startsWith('#')) return String.fromCodePoint(Number(code.slice(1)))
    return ENTITIES[code] ?? all
  })
}

/**
 * Parse an XML document into its root element. Declarations, comments and attributes are skipped.
 *
 * This is a small parser for well-formed documents as the ISMRMRD header, not a validating XML parser.
 *
 * @param xml - Text of the document.
 * @returns The root element.
 * @throws If the document is malformed: tags do not match, or there is not exactly one root element.
 */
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
