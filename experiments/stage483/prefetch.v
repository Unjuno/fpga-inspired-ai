// One front word plus a synchronous RAM tail. A pop prefetches the next head.
module head #(parameter DEPTH=6, REFRAME=0)(
    input clk,input reset,input valid,input first,input last,
    input [31:0] din,output ready,output [31:0] bus,output result,output [59:0] sums);
localparam W=REFRAME ? 32 : 34;
reg [$clog2(DEPTH+1)-1:0] count;
reg [7:0] rd,wr;
reg [1:0] phase;
wire consume;
wire empty=count==0;
wire available=!empty || valid;
assign ready=!reset && (count<DEPTH || consume);
wire push=valid && ready && !(empty && consume);
wire pop=!empty && consume;
wire fetch=pop && count>1;
wire fill=push && (empty || (pop && count==1));
wire store=push && !fill;
wire [W-1:0] incoming={first,last,din};
(* ram_style="block" *) reg [W-1:0] mem[0:255];
reg [W-1:0] prefetched,front;
reg use_ram;
always @(posedge clk) begin
    if(store) mem[wr]<=incoming;
    if(fetch) prefetched<=mem[rd];
    if(reset) begin
        count<=0; rd<=0; wr<=0; use_ram<=0; phase<=0;
    end else begin
        if(push && !pop) count<=count+1;
        if(pop && !push) count<=count-1;
        if(store) wr<=wr+1;
        if(fetch) begin rd<=rd+1; use_ram<=1; end
        if(fill) begin front<=incoming; use_ram<=0; end
        if(available && consume) phase<=phase+1;
    end
end
wire [33:0] word=empty ? incoming : (use_ram ? prefetched : front);
wire start_term=REFRAME ? phase==0 : word[33];
wire end_term=REFRAME ? phase==3 : word[32];
core engine(clk,reset,available,start_term,end_term,word[31:0],consume,bus,result,sums);
endmodule
