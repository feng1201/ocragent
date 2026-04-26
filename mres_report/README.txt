LAST UPDATED: [18/01/2026]
MRes Progression Report (Mid-Term Review)-COMPLETE GUIDE
===========================================
University of Nottingham Ningbo China
Version 1.0

CONTENTS:
1. Quick Start
2. File Structure
3. How to Use This Template
4. Filling Your Information
5. Overleaf

1. QUICK START
-------------
1. Download ALL files to one folder
2. Open main.tex in a LaTeX editor
3. Compile main.tex (use PDFLaTeX)
4. Fill your information (Section 4)

RECOMMENDED: Use Overleaf (see Section 5)

2. FILE STRUCTURE
-----------------
Essential files (DO NOT DELETE):
    main.tex          # Master file - COMPILE THIS
    preamble.tex      # Settings 
    frontmatter.tex   # Title page, abstract, Research Outputs, List of Abbreviations - EDIT
    backmatter.tex    # Setting of References & Appendices- EDIT
    logo.jpg          # University logo
    references.bib    # Bibliography-Edit

Chapter files (EDIT THESE):
chapters/
    01-introduction.tex
    02-literature.tex
    03-methodology.tex
    04-results.tex
    05-conclusions.tex
--------------------------
Important Note:
    preamble.tex      #     Contains required packages and settings:
                      #     Document class and page layout
                      #     All LaTeX packages (graphicx, geometry, etc.)
                      #     Font settings (Times New Roman, 12pt)
                      #     Heading formatting (chapter/section styles)
                      #     Table of Contents formatting
                      #     Bibliography style (APA)
                      #     Line spacing (1.5)
                      #     Margins (1 inch all sides)
                      #     Hyperlink settings
                      #     WARNING: Only edit this file if you need to:
                      #         Add new packages (e.g., \usepackage{newpackage})
                      #         Add custom commands
---------------------------
3. HOW TO USE THIS TEMPLATE
---------------------------
A. LOCAL LaTeX EDITORS (TeX Live, MiKTeX):
     Open main.tex.
     Compile with PDFLaTeX.
     Run BibTeX for references.
     Compile with PDFLaTeX twice more.

B. OVERLEAF (RECOMMENDED - see Section 5):
     Upload all files.
     Click "Recompile".
     Automatic reference processing.

4. FILLING YOUR INFORMATION
---------------------------
A. ESSENTIAL EDITS (must complete):

   1. frontmatter.tex:
        Fill in ALL table cells.
        Write your abstract.
        Add the list of tables.
        Add the list of figures.
        Add the list of abbreviations.

    
   2. chapters/ folder:
        Open each .tex file.
        Write your chapter content.
      

   3. references.bib:
        Add your bibliography entries.
        Use BibTeX format.

   4. In backmatter.tex:
        Adjust the references settings if needed.
        Add or remove appendix content.


5. OVERLEAF (HIGHLY RECOMMENDED)
---------------------------------------------
Overleaf is highly recommended for managing LaTeX files because:
    No installation is required.
    It has automatic compilation.
    It supports real-time collaboration.
    It includes built-in error checking.
    It provides cloud backup.

