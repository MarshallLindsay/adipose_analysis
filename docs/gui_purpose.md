

The GUI should prompt the user to select a folder containing their CZI data.

It should then populate a list of files the user can select from.

Once the user selects a file, it should populate a results directory for that file, and read / save the metadata associated with it.

It should then present an overview of the whole slide, downscaled from the CZI pyramid. The user places points on that overview to outline a region. With three or more points, the same view shows a semi-transparent polygon for review. Approving the region saves it and walks the image chunks, limited to chunks that touch the polygon. Opening the file again starts on the overview with the saved polygon drawn, and approving it resumes the walk.

For the chunk view the user should have two buttons - a 'next' and a 'previous' to move between 3×3 blocks of chunks.

It should parse the selected folder creating the metadata files.



The GUI package should be able to support the ability for the user to 'click' on the image chunk in multiple locations, place a 'dot' where they clicked, and register where at in the image they clicked.