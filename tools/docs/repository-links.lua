-- Keep source and evidence links relative in Markdown. The HTML book is served
-- from docs/, so repository paths outside that directory need hosted URLs.
local path = pandoc.path
local repository = "https://github.com/tumlinso/Cellerator"

local function normalize_absolute(filename)
  local parts = {}
  for part in filename:gmatch("[^/]+") do
    if part == ".." then
      table.remove(parts)
    elseif part ~= "." then
      table.insert(parts, part)
    end
  end
  return "/" .. table.concat(parts, "/")
end

local function link_source(filename)
  local file = io.open(filename, "r")
  if file == nil then
    return filename
  end
  local body = file:read("*a")
  file:close()
  -- Some chapters consist solely of an include of the canonical root text.
  body = body:gsub("^%-%-%-\r?\n.-\r?\n%-%-%-%s*", "", 1)
  local include = body:match("^%s*{{<%s*include%s+([^%s]+)%s*>}}%s*$")
  if include then
    return path.join({ path.directory(filename), include })
  end
  return filename
end

function Pandoc(document)
  if not FORMAT:match("^html") or not quarto.project.directory then
    return document
  end
  local project = normalize_absolute(quarto.project.directory)
  local root = path.directory(project)
  local source = link_source(quarto.doc.input_file)
  local base = path.directory(source)
  local root_prefix = root .. "/"

  return document:walk({
    Link = function(link)
      local filename, suffix = link.target:match("^([^?#]*)(.*)$")
      if filename == "" or filename:sub(1, 1) == "/" or filename:match("^%a[%w+%.%-]*:") then
        return nil
      end
      local resolved = normalize_absolute(path.join({ base, filename }))
      if resolved == project or resolved:sub(1, #project + 1) == project .. "/" then
        return nil
      end
      if resolved == root then
        link.target = repository .. "/tree/main" .. suffix
        return link
      end
      if resolved:sub(1, #root_prefix) ~= root_prefix then
        return nil
      end
      local decoded = resolved:gsub("%%(%x%x)", function(hex)
        return string.char(tonumber(hex, 16))
      end)
      local directory = filename:sub(-1) == "/" or pcall(pandoc.system.list_directory, decoded)
      local mode = directory and "/tree/main/" or "/blob/main/"
      link.target = repository .. mode .. resolved:sub(#root_prefix + 1) .. suffix
      return link
    end,
  })
end
