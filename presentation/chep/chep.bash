chep-env(){ echo -n ; }
chep-e(){  chep-cd ; vi chep.txt ; }
chep-vi(){ vi $BASH_SOURCE ; }
chep-cd(){ cd $(env-home)/presentation/chep ; }

chep-notes(){ cat << EON

CHEP
====



CHEP 2027 
----------

Dear All,

The 29-th Conference on Computing in High Energy and Nuclear Physics (CHEP)
will take place in Bucharest, Romania, hosted by POLITEHNICA Bucharest, from
13-17 September 2027.  CHEP is the flagship international forum for the
computing, networking, and software communities powering high-energy and
nuclear physics. With the High-Luminosity LHC era fast approaching, CHEP 2027
will focus on the critical technologies needed for exabyte-scale readiness,
from adapting software for heterogeneous computing architectures across
globally distributed infrastructures to deploying AI and machine learning in
reconstruction, simulation, analysis, and operations. Beyond HEP and NP, the
conference welcomes contributions from adjacent data-intensive fields,
including astrophysics, intensity-frontier particle physics, and quantum
computing, fostering cross-disciplinary exchange on the next generation of
scientific computing.

Further details, conference poster, and key upcoming dates are available on the
CHEP 2027 page https://chep2027.upb.ro

Please note that registration and abstract submission will open on 15 December 2026.
We would be grateful if you could share this announcement with your community.
We look forward to welcoming you to Bucharest in 2027!
Best regards,
Mihai Carabas (on behalf of the LOC)




CHEP 2027, Bucharest, Romania, 13-17 September 2027 
-----------------------------------------------------

* a previous CHEP was Sofia, Bulgaria - not far away



Dear Publication Committee and Collaborators,

The PDF of my CHEP 2026 proceedings paper: 

   "Opticks: GPU Accelerated Optical Photon Simulation for JUNO and Other Experiments"

is linked from https://juno.ihep.ac.cn/cgi-bin/Dev_DocDB/ShowDocument?docid=15356

The submission deadline is one week from today on Friday 25 Sep 2026.
Comments/suggestions are very welcome.

Simon



CHEP 2026 Comments
-------------------

Thank you for your contribution. Can you please check the comments from the
reviewer, and upload both the new version, and again the publication rights
form?

I read the manuscript with great interest. I recommend publication after very
minor revision. The paper describes a novel way of merging hits on the GPU,
moving work previously on the CPU to GPU speed up the processing time by
approximately seven in the case of JUNO double-muon event producing 150 million
photons.

I would like to ask the authors to reconcile Table 2’s reported lite-mode
speedups of 31× and 221× with the stated CPU baseline of 6,904 seconds, which
gives 40.6× and 290×. The caption should also identify the CPU model.
Additionally do the timings exclude initialization?

Furthermore could the authors describe what is a “single-pass”? Some additional
details -- e.g. selection, sorting, and reduction stages, including how their
temporary memory limits launch capacity -- would be useful to see.

Could the authors describe whether they did validation on the hit counts and
earliest arrival times for every PMT between the old and the new version? Does
the 16-bye record retain full precision?

(In the outlook I believe that the Simphony liquid argon benchmark used 14.7
kt, not 1.4 kt.) You may apply the modifications to your paper and submit the
modified version (together with any additional files) for review.

In order to do that please proceed to your paper page:

https://indico.cern.ch/event/1471803/papers/6967960/



ORCHID
-------

* https://orcid.org/0009-0005-2227-2466



CHEP 2026 Proceedings Reviewing
--------------------------------

* https://indico.cern.ch/event/1471803/papers/6967960/


Submitted documents from ~/opticks_refs
-----------------------------------------

::

    zeta:opticks_refs blyth$ l | head -4
    total 7344544
         0 drwxr-xr-x  465 blyth  staff      14880 Sep 24 14:36 .
     14008 -rw-r--r--@   1 blyth  staff    7170940 Sep 24 14:34 opticks-blyth-chep2026-v1.pdf
       792 -rw-r--r--@   1 blyth  staff     404037 Sep 24 14:18 publication_right_form.pdf



CHEP 2026 Proceedings
-----------------------

::

    Dear All, 

    As the email subject says, the deadline for proceedings submissions has been
    extended to 25 September 2026.

    Best,
    Phat


* 25th September - last Friday in September
* One week before then is the coming Friday 18th



* ORIGINAL : 28 August 2026: Proceeding submission deadline.
* 4 December 2026: Revised proceedings submission deadline.
* 26 February 2027: Proceeding to be available.



PROCEEDINGS SUBMISSION
------------------------


Instructions

* https://indico.cern.ch/event/1471803/page/40062-proceedings


My contribution page

Login
~~~~~

1. click "Login" at top right
2. scrub and default junk in the Username field - enter "blyth@ihep.ac.cn"
3. that does not work - so try "Home Institute/eduGain" button to the right
4. click "The Institute of High Energy Physics of Th" ihep.ac.cn - single item in the list
5. familiar "Our Identity Provider" logo should appear with Username/Password fields
6. click on the "Username" field and select "blyth45(23 Jun 2026)/code.ihep.ac.cn" from the OS-or-browser remebered listA
7. click "Login"
8. Now the top right of indico pages should show "S. blyth45" showing within dropdown "blyth@ihep.ac.cn"

On the CHEP contribution page a "Peer reviewing" section should now appear with a "Submit Paper" button

* https://indico.cern.ch/event/1471803/contributions/6967960/



INDICO.CERN.CH LOGIN CAUTION
-------------------------------

* can login using google or github - simon.c.blyth@gmail.com - but then lack write permission
* must login using "blyth@ihep.ac.cn" to have write permission


May 27, 2026, 2:57 PM - 3:15 PM


* https://indico.cern.ch/event/1471803/timetable/#20260525.detailed
* https://indico.cern.ch/event/1471803/contributions/6967960/
* https://indico.cern.ch/event/1471803/sessions/624974/#20260527



CHEP 2024 PROCEEDINGS
----------------------

* https://www.epj-conferences.org/articles/epjconf/abs/2025/22/contents/contents.html




MHMK 301



Mar 23 (Mon) : Made Registration Request
-------------------------------------------

* Reference: #385 Date: Mar 23, 2026 



March 17 ? Thinking about Registration
---------------------------------------


https://indico.cern.ch/event/1471803/overview

It is important to note that if you are not listed on any abstracts and don't
use an institutional email address (University or research institute), the LOC
can't issue you an invitation letter. 

Regarding the visa application letter, we will provide it only for participants
whose nationalities are not eligible for visa exemption when entering Thailand.
Please check the details at the Thai Embassy in your country or the visa
information page here.





CHEP 2026 : 25-29 May 
======================



Dear simon blyth,

We're pleased to announce that your abstract "Opticks: GPU Accelerated Optical
Photon Simulation for JUNO and Other Experiments" with ID #229 has been
accepted in track "Track 5 - Event generation and simulation" (Poster
Presentation).

See below a summary of your submitted abstract:
Conference: 28th Conference on Computing in High Energy and Nuclear Physics (CHEP 2026)
Submitted by: simon blyth
Title: Opticks: GPU Accelerated Optical Photon Simulation for JUNO and Other Experiments
Authors: Simon Blyth
Co-authors:
Track classification: Track 5 - Event generation and simulation
Presentation type: Poster Presentation

Please ensure that the Indico submission
(https://indico.cern.ch/event/1471803/abstracts/198887/) is updated with the
final speaker and authors before March 31, 2026.

The registration form for CHEP2026 is available
https://indico.cern.ch/event/1471803/registrations/120899/
Final registration deadline: April 24 2026 (early-bird registration deadline is
March 23, 2026),

Find information for planning your travel at
https://indico.cern.ch/event/1471803/page/39490-information.

Kind regards,
The organizers of 28th Conference on Computing in High Energy and Nuclear
Physics (CHEP 2026)

--
Indico :: Call for Abstracts
https://indico.cern.ch/event/1471803/




Dear simon blyth,

We've received your abstract "Opticks: GPU Accelerated Optical Photon
Simulation for JUNO and Other Experiments" to which we have assigned id #229.

Kind regards,
The organizers of 28th Conference on Computing in High Energy and Nuclear Physics (CHEP 2026)

--
Indico :: Call for Abstracts
https://indico.cern.ch/event/1471803/





* https://indico.cern.ch/event/1471803/abstracts/


Dear All,

The next Conference on Computing in High Energy and Nuclear Physics (CHEP) will take place at
Chulalongkorn University in Bangkok, Thailand, from 25-29 May 2026.

As you know, CHEP is the forum for discussing computing, networking, and software challenges of large-scale,
data-intensive scientific experiments in high-energy and nuclear physics, experiments that process and analyze
exabytes of data using globally distributed resources. Beyond HEP, the conference welcomes contributions from
a wide range of data-intensive and large-scale data processing fields. It offers an excellent opportunity for
interdisciplinary exchange, including (but not limited to) applications in astronomy, biology, medicine, and quantum computing.

Further details are available on the conference Indico page:
https://indico.cern.ch/e/chep2026
The first bulletin and poster are attached with this email and highlights the key dates [1].
Please note that registration and abstract submission will open on 1 October 2025.

We would be grateful if you could share this announcement with your community.

We look forward to welcoming you to Bangkok in 2026!

Best,
Phat S. (on behalf of the Local Organization Committee)

[1]
Key dates:
1 October 2025: Abstract submission opens
1 October 2025: Conference registration opens
1 November 2025: Payment opens (Credit card or transfer are accepted)
19 December 2025: Abstract submission deadline
16 February 2026: Notification of abstract acceptance
16 March 2026: Early registration deadline
27 April 2026: Final registration deadline
25-29 May 2026: CHEP 2026 Conference. See you in Bangkok, THAILAND!

----------------------------------------------
SRIMANOBHAS Phat
+++++++++++++++++++++
Department of Physics,
Faculty of Science,
Chulalongkorn University,
Pathum Wan, Bangkok, Thailand 10330
Tel: +66-(0)2-218-7693
Email: norraphat.s@chula.ac.th
+++++++++++++++++++++
CERN
1211 Geneva 23, Switzerland
CMS Collaboration
Office: 40-5-A27
Tel: +41-(0)75-411-2121
Email: phat.s@cern.ch
----------------------------------------------




CHEP Proceedings 2024
======================



Submitted : Wednesday February 12th 


* https://indico.cern.ch/event/1338689/papers/6016185/



* https://indico.cern.ch/event/1338689/papers/



* http://pdf-analyser.edpsciences.org/





Dear CHEP contributors,
 
We are now accepting the proceeding papers with the hard deadline for sending
the complete draft by Feb 28 2025.  There will be no further deadline
extensions because of the strict publication timeline. Please refer to our web
page for more information:
https://indico.cern.ch/event/1338689/page/36591-paper-submission. Should you
need help with the submission, please send a message to chep2024-pc@cern.ch.

Authors are strongly encouraged to consult the official journal guidelines before sending inquiries to the PCs:

Instructions "how to prepare your article":
 
* https://www.epj-conferences.org/doc_journal/woc/pdf_guidelines.pdf

Publication right form (to be signed by at least one of the authors):

* https://www.epj-conferences.org/doc_journal/woc/publication_right_form.pdf

Ethical rules 

* https://www.epj-conferences.org/about-the-journal/publishing-policies-ethics 

and General editorial guideline 

* https://www.epj-conferences.org/doc_journal/woc/epjconf_editorial_guidelines.pdf

The templates are available at: 

* https://www.epj-conferences.org/for-authors. 

We will use the single-column version, and because of the guidelines from the
journal, we encourage authors to choose a latex template. NOTE: the templates
should not be changed or adjusted apart from the content you put in.

Please take great care of preparing the correct author list with proper
affiliations. Any corrections after the publication has been accepted will not
be possible (this would be required to write an addendum to the online issue at
a price tag we cannot cover).

Finally, the journal requires that a plagiarism report be sent along with the
paper. The journal's rules can be consulted here:
https://publicationethics.org/cope-positions#plagiarism.

On behlf of IAC, LOC and PC Tomasz Szumlak












Dear simon,

We invite you to submit proceedings for your CHEP contribution on:

Opticks : GPU ray trace accelerated optical photon simulation

You can find all details on the Indico web page: https://indico.cern.ch/event/1338689/page/36591-paper-submission

The submission deadline is set to January 31st 2025, since the reviewing process will take some time.

Best,

Dorothea, Katy, Markus, Stephan (PC chairs)



https://indico.cern.ch/event/1338689/abstracts/175263/







CHEP 2024 registration
=======================



Dear simon,

You can now check the schedule of your contribution Opticks : GPU ray trace
accelerated optical photon simulation under "My Contributions" on the main page
of CHEP24: https://indico.cern.ch/e/chep24

Please note that talks are 15 + 3 minutes, which have to be respected strictly
because of the packed schedule.

Best regards,
the CHEP24 Programme Committee

* https://indico.cern.ch/event/1338689/contributions/mine

* https://indico.cern.ch/event/1338689/contributions/6016185/

21 Oct 2024, 16:45
18m
Room 1.B (Medium Hall B) 





Dear Marta, 

Thank you for your response. However our secretary, Tian Lei,  
advised me that because of an upcoming holiday in China it is 
highly likely there is insufficient time to: 

1. get approval + do the direct transfer from IHEP to you 
2. request + receive signed invitation letter from you 
3. use signed invite to make trip approval request submitted 
   before an upcoming holiday in China from Oct 1->7

Due to the urgency, I have enlisted help from a Chinese colleague, 
ZHANG HAO SEN, who has today initiated the Wire transfer to you
on my behalf from his ICBC account (Industrial and Commercial Bank of China)
The Wire transfer annotation is:

    SIMON CHARLES BLYTH, PRELIMINARY DOCUMENT NO.454, REGISTRATION NUMBER 481    

The amount sent is 850 EUR, more than 825 EUR to cover charges. 
I hope the money arrives quickly, enabling my registration to be 
approved in order that I can receive the signed invitation letter before
September 30th.   

Sincerely, 
Simon C Blyth









* https://indico.cern.ch/event/1338689/registrations/99376/?token=114a148c-8909-422f-b9c6-fddf4fb32ad0

* https://www.airbnb.co.uk/rooms/15705225?location=Krak%C3%B3w%20Old%20Town%2C%20Pa%C5%84skie%20Pola%2C%20Lesser%20Poland%20Voivodeship%2C%20Poland&search_mode=regular_search&check_in=2024-10-20&check_out=2024-10-23&source_impression_id=p3_1726813441_P3pO7F539WUVSigz&previous_page_section_name=1001&federated_search_id=404a5b76-0f9f-4da7-8229-01c5774b770e



Registered using simon.c.blyth@gmail.com::

    825 EUR




* https://indico.cern.ch/event/1338689/registrations/99376/

Registration is open
Deadline 29 Sept 2024

825.00 EUR

Conference 	21-25.10.2024
 


Registration for CHEP 2024 in Krakow is almost finished! Please hurry up if you
want to attend.  We close the registration on September 23 and we expect the
electronics payment by September 30.  There will be a possibility of paying on
the spot. If you want to choose this option, please let us know upfront.

I hope to see you soon in Krakow!



McGill, Montreal, Canada
==========================

Electronic Travel Authorization (eTA)

For visits of up to 6 months or to transit via a Canadian airport.
Cost: CAN $7



CHEP 2024 travel
==================


Travel Discounts for CHEP 2024 Conference Attendees

Participants of the the 27th International Conference on Computing in
High-Energy & Nuclear Physics and their travel partners can benefit from
discounts of up to 16% on LOT Economy Class travel and up to 21% on LOT Premium
Economy Class and LOT Business Class travel to Kraków. The offer is limited to
the travel period: 17.10.2024 to 27.10.2024. 

The discount is granted based on the promotional code: 06WPK28, which must be
entered in the field "Promo Code" when booking a ticket via www.lot.com;

Discounted tickets are valid for travel between 17.10.2024 to 27.10.2024.





29th Geant4 Collaboration Meeting 7-11 October
-------------------------------------------------

29th Geant4 Collaboration Meeting, INFN LNS Laboratories, 
Catania (Italy), 10/7/2024 - 10/11/2024


12-18 October : inbetween
---------------------------




Thu May 9 2024
----------------

Your abstract 'Opticks : GPU ray trace accelerated optical photon simulation' has been successfully submitted. It is registered with the number #239. 

* https://indico.cern.ch/event/1338689/abstracts/175263/


CHEP 2024 : (10 May) : 19-25 October, AGH University, Jagiellonian University
==============================================================================

Submission deadline: 10 May 2024



https://indico.cern.ch/event/1338689/page/31560-call-for-abstracts


* The recommended length of an abstract is 100-250 words, but there is no hard limit.
* Carefully select a track. This decision should be based on what problem it tries to solve, 
  not which tool is used for it. For example, "ML-based simulation of detector interactions" goes into the simulation track.
* If you have difficulty selecting a track from the list, please send an email to chep2024-abstracts@cern.ch explaining the problem.



Dear colleagues,

Following the abstract submission we now opened the registration to the conference.

Please visit our website:

https://indico.cern.ch/e/chep24

and go to the Registration item on the menu.
     Should you have any questions, please contact us at:chep2024-general@cern.ch.

Sincerely,
Tomasz, Agnieszka, Markus, Sang Un, Katy and Dorothea, we have now opened the registration for (Conference and PC chairs).





* Krakow ?

We are delighted to invite you to participate in the upcoming CHEP 2024
conference, which will be held from 19 October to 25 October 2024. The 
conference, hosted by AGH University, Institute of Nuclear Physics – Polish
Academy of Sciences, and Jagiellonian University, promises to be an engaging
event for all computing professionals active in the field of High Energy
Physics. The CHEP 2024 conference serves as a platform for researchers,
academics, industry experts, and practitioners to come together and exchange
ideas, share insights, and discuss the latest advancements in our field.

We are currently accepting abstract submissions for presentations. Abstracts
should be submitted through our online portal by

the abstract closing day - 5 May 2024. 

Please visit for the detailed submission guidelines and instructions our website:

https://indico.cern.ch/e/chep24

Should you have any questions or require further information, please do not 
hesitate to contact us at chep2024-abstracts@cern.ch. Also, please have a look
at our first
bulletin:https://indico.cern.ch/event/1338689/page/32183-announcements

We are excited to receive your abstract and welcome you to the CHEP 2024 conference.
Sincerely,
Tomasz, Agnieszka, Markus, Sang Un, Katy and Stephan (Conference and PC chairs).






CHEP 2023 : May 8-12 
==========================

* https://www.jlab.org/conference/CHEP2023
* https://simoncblyth.bitbucket.io/


* http://localhost/env/presentation/opticks_20230508_chep.html


* https://www.epj-conferences.org/articles/epjconf/abs/2024/05/epjconf_chep2024_11014/epjconf_chep2024_11014.html


Proceedings online : May 9 2024
------------------------------------

We are pleased to announce that the CHEP 2023 Conference Proceedings are now online (EPJ WoC volume 295).

  https://www.epj-conferences.org/articles/epjconf/abs/2024/05/contents/contents.html

There were 387 contributed articles this year.  A huge thank you to the authors, Program Committee, and Track Conveners for all their work!

We look forward to seeing you at CHEP 2024 in Krakow this fall.

Sincerely,

CHEP 2023 LOC Chairs & Program Committee



PS. Article selection for the 5-10 Proceedings papers to be recommended for long-paper publication in a Frontiers for Big Data "CHEP 2023" research topic is in progress.  Authors of selected papers will be contacted in the near future.


Proceedings accepted : Thu Dec 7 2023
---------------------------------------

* https://indico.jlab.org/event/459/papers/11811/

Proceedings submission : Wed Sep 6 
-------------------------------------

* NOTICE DEADLINE MOVED TO : 23 Sept 2023, 03:00

* ~/opticks_refs/opticks-blyth-chep2023-v0.pdf
* ~/opticks_refs/chep2023_signed_publication_right_form.pdf 

HMM: SEEMS NO WAY TO SUBMIT THE RIGHTS FORM ?   

* https://indico.jlab.org/event/459/papers/11811/
* https://indico.jlab.org/event/459/contributions/11811/


Proceedings machinery : epjconf-
------------------------------------


Ziyan : email Aug 8
----------------------

Hi Simon,

Could you please add this in the proceeding of CHEP 2023:

This work is supported by National Natural Science Foundation of China (NSFC)
under grant No. 12275293.

Thank you.


Special Notes
----------------

* from https://indico.jlab.org/event/459/

CHEP 2023 Proceedings are under development and will be published through the
EPJ Web of Conferences in the new year.  If you gave a presentation at CHEP
2023, please watch your email and/or review the article submission process
under Proceedings for instructions.

* https://indico.jlab.org/event/459/page/356-proceedings


Each article shall have at most 8 pages (references included) and use a
single-column format. This applies to parallel oral presentations and posters. 





Proceedings
--------------

* https://indico.jlab.org/event/459/page/356-proceedings

CHEP 2023 will be publishing a peer-reviewed proceedings following the
conference. All presenters will be invited to contribute. Paper length is
flexible but, following prior guidelines, something on the order of 8--12 pages
(including figures) is average.

Deadlines for that stage will be finalized soon.  Presenters can anticipate a
nominal July 2023 timeframe for submission.

Additional details will be posted here when they are available.  Deadlines will
be publicized shortly.

* https://indico.jlab.org/event/459/attachments/9030/13097/epj-woc-latex.zip



Ideas for slides
-------------------

* Hidden benefits of bringing optical simulation to GPU 

  * it improves CPU simulation : due to the testing 
  * U4Recorder every point 


Abstract
----------

Opticks : GPU Optical Photon Simulation using NVIDIA OptiX 7 and NVIDIA CUDA

Opticks is an open source project that accelerates optical photon simulation by
integrating NVIDIA GPU ray tracing, accessed via the NVIDIA OptiX 7 API, with
Geant4 toolkit based simulations. A single NVIDIA Turing architecture GPU has
been measured to provide optical photon simulation speedup factors exceeding
1500 times single threaded Geant4 with a full JUNO analytic GPU geometry
automatically translated from the Geant4 geometry. Optical physics processes of
scattering, absorption, scintillator reemission and boundary processes are
implemented in CUDA based on Geant4.  Wavelength-dependent material and surface
properties as well as inverse cumulative distribution functions for reemission
are interleaved into GPU textures providing fast interpolated property lookup
or wavelength generation.

In this work we describe the near complete re-implementation of geometry and
optical simulation required to adopt the entirely new NVIDIA OptiX 7 API, with
the implementation now directly CUDA based with OptiX usage restricted to
providing intersects.  The new Opticks features a modular many small header
design that provides fine grained testing both on GPU and CPU as well as
substantial code reductions from CPU/GPU sharing.  Enhanced modularity has
enabled CSG tree generalization to support "list-nodes", similar to
G4MultiUnion, that improve performance for complex CSG solids.  Recent addition
of support for interference effects in boundaries with multiple thin layers,
such as anti-reflection coatings and photocathodes, using CUDA compatible
transfer matrix method (TMM) calculations of reflectance, transmittance and
absorptance is also reported.


PRIMARY TOPICS, AFTER CONTEXT DESCRIPTION
-------------------------------------------

15min talk (including questions) so need to aim to limit to 15 slides
(except very fast ones like renders) : but as its not me presenting 
need to make the slides rather complete and self explaining

Emphasis split between the three primary topics 60:20:20 ? 
If context takes ~5 slides, only ~10 slides : so split is 6, 2, 2 


0. context (~5 slides)

1. full re-impl (~6 slides) : Bulk of work, but software design is not so gripping to present  

  * TODO: cherry pick from presentations over past 2 years

2. CSG list nodes (~2 slides) 

   * tree balancing problem
   * more closely matching intersection approach to the details of the geometry

3. TMM  (~2 slides)



THOUGHTS

* smaller topics can use existing presentation slides almost asis 
* how to present the full re-impl not so easy 



Review vCHEP 2021 talk : what stage was I at 
-----------------------------------------------

* https://simoncblyth.bitbucket.io/env/presentation/opticks_vchep_2021_may19.html
* that talk was real short (15min), better to look at other talks at close to that time to get a more detailed view 
* CSGFoundry was brand new in separate repo, was just at geometry stage, not simulation 


Review Opticks developments since May 2021, update progress notes, decide on the topics to highlight
------------------------------------------------------------------------------------------------------

* re-implemented optical photon simulation in CUDA (not OptiX), NVIDIA OptiX 7 just used for geometry intersection
* CSG List Nodes
* TMM 


Other topics:

YES:

* "simtrace" 2D slicing  : needed as illustrations use it 

NO: Skipping topics that are not easy to explain or not fully baked

* Geant4 Z-cutting trees : ?
* Cerenkov : s2 integration
* Cerenkov : inverse transform wavelength does better in float precision that rejection sampling 
* CSG sub-sub-"bug"




Cherry pick
--------------

https://simoncblyth.bitbucket.io/env/presentation/juno_opticks_cerenkov_20210902.html 

* p17: GPU counterpart header pattern 

https://simoncblyth.bitbucket.io/env/presentation/opticks_autumn_20211019.html

* p29 : early GPU simtrace description



Need way to express that NVIDIA is proceeding with ray tracing performance inprovement
----------------------------------------------------------------------------------------


* https://www.cgdirector.com/nvidia-graphics-cards-order-performance/
* https://hothardware.com/news/nvidia-gpu-technology-delivers-a-ray-tracing-performance-lift
* https://research.nvidia.com/publication/2022-01_GPU-Subwarp-Interleaving


* turing, ampere, ada

* https://www.nvidia.com/en-gb/geforce/ada-lovelace-architecture/

  * Third-Gen RT Cores


* https://www.techpowerup.com/299092/nvidia-adas-4th-gen-tensor-core-3rd-gen-rt-core-and-latest-cuda-core-at-a-glance

Sep 21st, 2022 08:47 Discuss (22 Comments)
Yesterday, NVIDIA launched its GeForce RTX 40-series, 

The third-generation RT Core being introduced with Ada offers twice the
ray-triangle intersection performance over the "Ampere" RT core, and introduces
two new hardware components—Opacity Micromap (OMM) Engine, and Displaced
Micro-Mesh (DMM) Engine. OMM accelerates alpha textures often used for elements
such as foliage, particles, and fences; while the DMM accelerates BVH build
times by a stunning 10X. DLSS 3 will be exclusive to Ada as it relies on the
4th Gen Tensor cores, and the Optical Flow Accelerator component on Ada GPUs,
to deliver on the promise of drawing new frames purely using AI, without
involving the main graphics rendering pipeline.



* https://www.titancomputers.com/What-Is-the-Difference-Between-RTX-Core-Generations-s/1225.htm

* 20-series  1st gen RT cores  Turing 
* 30-series  2nd gen RT cores  Ampere
* 40-series  3rd gen RT cores  Ada Lovelace

* https://www.nvidia.com/en-gb/design-visualization/rtx-6000/
* https://www.nvidia.com/en-gb/technologies/ada-architecture/


* https://www.nvidia.com/en-gb/data-center/l40/

NVIDIA L40 GPU Unprecedented visual computing performance for the data center.  

* https://www.youtube.com/watch?v=PWcNlRI00jo

  GTC Sept 2022 Keynote
  
  07:42 Shader Execution Reordering 
  17:18 Turing, Ampere, Ada
  17:46 Geforce RTX 4090 

  https://images.nvidia.com/nvimages/gtc/pdf/NVIDIA_GTC2022_Fall_Highlights.pdf 

  https://images.anandtech.com/doci/17583/18947343.jpg  SER

  https://images.nvidia.com/aem-dam/Solutions/geforce/ada/ada-lovelace-architecture/nvidia-ada-gpu-science.pdf

  This is all about DLSS 3

  https://www.anandtech.com/show/17583/the-nvidia-geforce-project-beyond-and-gtc-fall-2022-keynote-live-blog-starts-at-8am-pt1500-utc 

  https://images.anandtech.com/doci/17583/19206531.jpg

  https://images.nvidia.com/aem-dam/en-zz/Solutions/technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-Whitepaper_1.0.pdf




EON
}



chep-wc(){ 
   chep-cd
   wc -w chep*_abstract.txt
}



